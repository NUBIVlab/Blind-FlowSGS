"""
    PRISM: Probabilistic and Robust Inverse Solver with Measurement-Conditioned Diffusion Prior for Blind Inverse Problems.
    Official implementation: https://github.com/Hopkins-CIG/PRISM.
"""

import torch
import tqdm

from utils.prior import prior_posterior_sample_whitened, prior_unwhiten

from . import BaseSampler
from .diffusion import ReverseSampler
from .langevin_dynamics import LangevinDynamics
from .lens_conditional import LensConditionalSampler
from .param_init import LensParamInitializer
from .scheduler import Scheduler


def get_exponential_decay_scheduler(num_steps, rho_max, rho_min, alpha=0.9):
    rho_steps = []
    rho = rho_max
    for i in range(num_steps):
        rho_steps.append(rho)
        rho = max(rho_min, rho * alpha)
    return rho_steps


class PRISM(BaseSampler):
    def __init__(
        self,
        img_shape,
        model,
        forward_operator,
        annealing_scheduler_config,
        diffusion_scheduler_config,
        lgvd_config,
        prior=None,
        param_dim=12,
        param_step='direct',
        param_rho_window=None,
        lens_conditional=None,
        device='cuda',
        **kwargs
    ):
        super(PRISM, self).__init__(img_shape, model, forward_operator, device=device)
        self.model.eval().requires_grad_(False)

        num_steps = annealing_scheduler_config['num_steps']
        self.img_rhos = get_exponential_decay_scheduler(num_steps=num_steps, **annealing_scheduler_config['img'])
        # Lens-parameter update: 'direct' runs Langevin on p(phi | x, y) with the prior score
        # (3 steps per iteration, as in BlindFlowSGS); 'split' is PRISM's split-Gibbs
        # likelihood step plus a proximal prior step, coupled at annealing.param.rho.
        if param_step not in ('direct', 'split'):
            raise ValueError(f'Unknown param_step: {param_step}.')
        self.param_step = param_step
        # Lens steps run only while rho_image lies in this window (GibbsDDRM's sigma_window). None: always.
        self.param_rho_window = None if param_rho_window is None else tuple(float(r) for r in param_rho_window)
        # split only: the forward-model parameters are NOT annealed, rho is constant, so the
        # split-Gibbs coupling (u - u_hat)/rho^2 keeps the same stiffness from the first
        # iteration to the last.
        self.param_rhos = [float(annealing_scheduler_config['param']['rho'])] * num_steps
        self.base_diffusion_scheduler = Scheduler(**diffusion_scheduler_config)
        self.diffusion_scheduler_config = diffusion_scheduler_config
        self.use_lgvd_img = bool(lgvd_config['img'].get('lgvd', False))
        self.tau = lgvd_config['tau']
        # Extra lens draws from p(lens | source, y) per joint sample (see samplers.lens_conditional).
        self.lens_conditional = LensConditionalSampler(tau=self.tau, **(lens_conditional or {}))
        self.img_lgvd = LangevinDynamics(tau=lgvd_config['tau'], **lgvd_config['img'])
        self.param_lgvd = LangevinDynamics(tau=lgvd_config['tau'], **lgvd_config['param'])
        # Without a prior the parameters are still sampled in whitened space, with an
        # identity whitening and no bounds, so the two paths share one code path.
        self.prior = prior if prior is not None else [{'type': 'flat'}] * param_dim
        self.param_dim = len(self.prior)
        # Parameter initialization: a prior draw (see samplers.param_init).
        self.param_initializer = LensParamInitializer(self.prior, device=device)

    def __call__(self, measurement, num_samples=1, verbose=True, inspect_trajectory=False, **kwargs):
        num_steps = len(self.img_rhos)
        pbar = tqdm.trange(num_steps) if verbose else range(num_steps)

        # 0. Initial samples. Parameters are carried in whitened space (see utils.prior)
        # and only mapped back to physical units where the simulator needs them.
        x = torch.randn(num_samples, *self.img_shape, device=self.device)
        u, phi = self.param_initializer(measurement, num_samples)
        # Split-Gibbs alternates likelihood and prior for each block, so diagnosing the
        # chain needs the state *between* them, not just at the end of an iteration:
        #   x_list[k] -> z_list[k] (likelihood) -> x_list[k+1] (prior)     image
        #   u_list[k] -> zu_list[k] (likelihood) -> u_list[k+1] (prior)    parameters
        # Differencing consecutive entries attributes the per-iteration movement, and the
        # noise it carries, to one step or the other.
        x_list, z_list, phi_list = [x.clone()], [], [phi.clone()]
        u_list, zu_list = [u.clone()], []

        for step in pbar:
            rho_image = self.img_rhos[step]
            rho_param = self.param_rhos[step]
            ratio = step / num_steps

            # 1. Image likelihood step, with phi fixed. The forward model is affine in the
            # source and the noise is Gaussian, so this conditional can be sampled exactly;
            # the Langevin path is the approximate fallback.
            if self.use_lgvd_img:
                z_x = self.img_lgvd.sample_image(x, self.forward_operator, phi, measurement, rho_image, ratio)
            else:
                z_x = self.forward_operator.proximal_generator_blind(x, phi, measurement, self.tau, rho_image)

            # 2. Image prior step (partial reverse diffusion).
            diffusion_scheduler = Scheduler.get_partial_scheduler(self.base_diffusion_scheduler, rho_image)
            sampler = ReverseSampler(diffusion_scheduler)
            with torch.no_grad():
                x = sampler.sample(self.model, z_x, SDE=True, verbose=False)

            z_u = u   # zu_list: the split likelihood-step output; a direct step has none and repeats u.
            if self.param_rho_window is None or self.param_rho_window[0] <= rho_image <= self.param_rho_window[1]:
                if self.param_step == 'direct':
                    # 3. Lens step: Langevin on p(phi | x, y) with the prior score, no split.
                    u = self.param_lgvd.sample_params_ula(
                        u, self.forward_operator, x, measurement, ratio, prior_specs=self.prior
                    )
                    z_u = u
                else:
                    # 3. Parameter likelihood step (Langevin dynamics on phi with the source fixed).
                    z_u = self.param_lgvd.sample_params(
                        u, self.forward_operator, x, measurement, rho_param, ratio, prior_specs=self.prior
                    )
                    # 4. Parameter prior step (split-Gibbs proximal against the prior).
                    u = prior_posterior_sample_whitened(z_u, self.prior, rho_param)
                phi = prior_unwhiten(u, self.prior)

            with torch.no_grad():
                if verbose:
                    loss = self.forward_operator.loss_blind(
                        self.forward_operator.unnormalize(x), phi, measurement
                    )
                    pbar.set_description(f'[PRISM] Avg. Error: {loss.sqrt().mean().cpu().item():.5e}')

            if inspect_trajectory:
                z_list.append(z_x.clone())
                x_list.append(x.clone())
                zu_list.append(z_u.clone())
                u_list.append(u.clone())
                phi_list.append(phi.clone())

        outputs = {
            'samples': x,
            'samples_lens_mass': phi[:, :5].contiguous(),
        }
        if self.param_dim >= 12:
            outputs['samples_lens_light'] = phi[:, 5:12].contiguous()
        if inspect_trajectory:
            outputs['x_list'] = torch.stack(x_list, dim=0)
            outputs['z_list'] = torch.stack(z_list, dim=0)
            outputs['phi_list'] = torch.stack(phi_list, dim=0)
            outputs['u_list'] = torch.stack(u_list, dim=0)
            outputs['zu_list'] = torch.stack(zu_list, dim=0)
        return self.lens_conditional(outputs, self.forward_operator, measurement, self.prior)
