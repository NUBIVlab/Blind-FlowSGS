"""
    GibbsDDRM: A Partially Collapsed Gibbs Sampler for Solving Blind Inverse Problems with Denoising Diffusion Restoration.
    Adpated from Blind Strong Gravitational Lensing Inversion: Joint Inference of Source and Lens Mass with Score-Based Models.
    Official implementation: https://github.com/sony/gibbsddrm.
"""

import numpy as np
import torch
import tqdm

from utils.prior import prior_unwhiten

from . import BaseSampler
from .langevin_dynamics import LangevinDynamics
from .lens_conditional import LensConditionalSampler
from .param_init import LensParamInitializer
from .scheduler import Scheduler


class GibbsDDRM(BaseSampler):
    def __init__(
        self,
        img_shape,
        model,
        forward_operator,
        diffusion_scheduler_config,
        guidance_config,
        lgvd_config,
        prior=None,
        param_dim=12,
        solver='heun',
        batch_size=256,
        lens_conditional=None,
        device='cuda',
        **kwargs
    ):
        super(GibbsDDRM, self).__init__(img_shape, model, forward_operator, device=device)
        self.model.eval().requires_grad_(False)
        if solver not in ('heun', 'euler'):
            raise ValueError(f'Unknown solver: {solver}.')
        self.solver = solver
        # Chains are independent, so they run `batch_size` at a time; this bounds the memory of
        # the guided score (a VJP through the denoiser) without changing the samples.
        self.batch_size = int(batch_size)

        # The reverse SDE is integrated in continuous time, so the scheduler supplies the time
        # grid and the functions s(t), sigma(t) rather than its precomputed Euler factors.
        self.scheduler = Scheduler(**diffusion_scheduler_config)
        self.sigma_fn, self.sigma_derivative_fn, _ = self.scheduler.get_sigma_fn(self.scheduler.schedule)
        self.scaling_fn, self.scaling_derivative_fn = self.scheduler.get_scaling_fn(
            diffusion_scheduler_config.get('scaling', 'none'))

        self.tau = float(guidance_config['tau'])
        # Extra lens draws from p(lens | source, y) per joint sample (see samplers.lens_conditional).
        self.lens_conditional = LensConditionalSampler(tau=self.tau, **(lens_conditional or {}))
        self.zeta = float(guidance_config.get('zeta', 1.0))
        self.rt_C = float(guidance_config.get('rt_C', 0.0))

        self.lens_sigma_window = tuple(float(s) for s in lgvd_config['sigma_window'])
        self.param_lgvd = LangevinDynamics(tau=self.tau, **lgvd_config)
        # Without a prior the parameters are still sampled in whitened space, with an
        # identity whitening and no bounds, so the two paths share one code path.
        self.prior = prior if prior is not None else [{'type': 'flat'}] * param_dim
        self.param_dim = len(self.prior)
        # Parameter initialization: a prior draw (see samplers.param_init).
        self.param_initializer = LensParamInitializer(self.prior, device=device)

    def _r(self, t):
        """Std of the Gaussian approximation to p(x0 | x_t), the paper's r_t^2 = sigma^2 (C^2 t^4 + 1):
        it loosens the likelihood early in the reverse process, and C = 0 gives r_t = sigma.
        PiGDM's own sigma^2 / (1 + sigma^2) saturates at high noise and makes the guided
        reverse SDE diverge under this VP prior."""
        return self.sigma_fn(t) * np.sqrt(self.rt_C ** 2 * t ** 4 + 1)

    def _diffusion(self, t):
        """g(t) = s(t) sqrt(2 sigma'(t) sigma(t))."""
        return self.scaling_fn(t) * np.sqrt(2 * self.sigma_derivative_fn(t) * self.sigma_fn(t))

    def _denoise(self, x, t):
        """Tweedie estimate x0hat = D(x / s, sigma), keeping the graph back to x for PiGDM."""
        x = x.detach().requires_grad_(True)
        with torch.enable_grad():
            x0hat = self.model(x / self.scaling_fn(t), torch.as_tensor(self.sigma_fn(t), device=x.device))
        return x, x0hat

    def _drift(self, x, x0hat, t, measurement, jacobians):
        """Reverse-time drift -(s'/s) x + 2 s^2 sigma' sigma grad log p_t(x | y) for a positive
        time step, with the likelihood score pulled from x0hat back to x_t."""
        sigma, s = self.sigma_fn(t), self.scaling_fn(t)
        llh, loss = self.forward_operator.pigdm_guidance_blind(x0hat, measurement, self.tau, self._r(t), jacobians)
        llh = torch.autograd.grad(x0hat, x, llh)[0]
        x, x0hat = x.detach(), x0hat.detach()
        score = (x0hat - x / s) / sigma ** 2 / s + self.zeta * llh
        drift = -self.scaling_derivative_fn(t) / s * x + 2 * s ** 2 * self.sigma_derivative_fn(t) * sigma * score
        return drift, loss

    def __call__(self, measurement, num_samples=1, verbose=True, inspect_trajectory=False, **kwargs):
        chunks = [self._sample(measurement, min(self.batch_size, num_samples - i), verbose, inspect_trajectory)
                  for i in range(0, num_samples, self.batch_size)]
        # Trajectories are (steps, samples, ...), so their chains concatenate along dim 1.
        outputs = {key: torch.cat([c[key] for c in chunks], dim=1 if key.endswith('_list') else 0)
                   for key in chunks[0]}
        return self.lens_conditional(outputs, self.forward_operator, measurement, self.prior)

    def _sample(self, measurement, num_samples, verbose, inspect_trajectory):
        time_steps = self.scheduler.time_steps
        num_steps = self.scheduler.num_steps
        pbar = tqdm.trange(num_steps) if verbose else range(num_steps)

        # 0. Initial samples. Parameters are carried in whitened space (see utils.prior)
        # and only mapped back to physical units where the simulator needs them.
        x = torch.randn(num_samples, *self.img_shape, device=self.device) * self.scheduler.sigma_max
        u, phi = self.param_initializer(measurement, num_samples)
        jacobians = self.forward_operator.linearize_blind(phi)
        x_list, phi_list, u_list = [x.clone()], [phi.clone()], [u.clone()]

        for step in pbar:
            t_cur, t_next = float(time_steps[step]), float(time_steps[step + 1])
            dt = t_cur - t_next
            x_req, x0hat = self._denoise(x, t_cur)

            # 1. Lens step (ULA on phi with the source fixed at its Tweedie estimate). x_t is
            # the output of the previous source step, so this is GibbsDDRM's ordering: the
            # source moves, then phi follows it before the next source step.
            if self.lens_sigma_window[0] <= self.sigma_fn(t_cur) <= self.lens_sigma_window[1]:
                u = self.param_lgvd.sample_params_ula(
                    u, self.forward_operator, x0hat.detach(), measurement, step / num_steps, prior_specs=self.prior
                )
                phi = prior_unwhiten(u, self.prior)
                jacobians = self.forward_operator.linearize_blind(phi)

            # 2. Source step: reverse SDE with the PiGDM likelihood, phi fixed. Stochastic Heun
            # reuses the Brownian increment in the corrector and averages drift and diffusion;
            # the last step falls back to Euler-Maruyama if it ends at sigma = 0.
            drift, loss = self._drift(x_req, x0hat, t_cur, measurement, jacobians)
            noise = np.sqrt(dt) * torch.randn_like(x)
            x_pred = x + drift * dt + self._diffusion(t_cur) * noise
            if self.solver == 'heun' and self.sigma_fn(t_next) > 0:
                drift_next, _ = self._drift(*self._denoise(x_pred, t_next), t_next, measurement, jacobians)
                x = x + 0.5 * (drift + drift_next) * dt + 0.5 * (self._diffusion(t_cur) + self._diffusion(t_next)) * noise
            else:
                x = x_pred

            if verbose:
                pbar.set_description(f'[GibbsDDRM] Avg. Error: {loss.sqrt().mean().cpu().item():.5e}')

            if inspect_trajectory:
                x_list.append(x.clone())
                phi_list.append(phi.clone())
                u_list.append(u.clone())

        outputs = {
            'samples': x,
            'samples_lens_mass': phi[:, :5].contiguous(),
        }
        if self.param_dim >= 12:
            outputs['samples_lens_light'] = phi[:, 5:12].contiguous()
        if inspect_trajectory:
            outputs['x_list'] = torch.stack(x_list, dim=0)
            outputs['phi_list'] = torch.stack(phi_list, dim=0)
            outputs['u_list'] = torch.stack(u_list, dim=0)
        return outputs
