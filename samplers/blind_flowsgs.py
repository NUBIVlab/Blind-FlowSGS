"""
    BlindFlowSGS: PRISM's split-Gibbs scheme with a flow-matching source-light prior.

    Mirrors samplers.prism.PRISM step for step -- Langevin on the source image, prior
    step on the source image, Langevin on the lens parameters, proximal prior step on
    the lens parameters -- but the source-light prior step integrates a stochastic
    interpolant instead of a partial reverse diffusion. This is the blind counterpart
    of samplers.flowsgs.FlowSGS, exactly as PRISM is the blind counterpart of PnP-DM.

    As in FlowSGS, the source-image prior step is chosen by `prior_step` ('flow' or 'mfm')
    and can be accelerated with a flow map while rho anneals (`accelerate`); see
    samplers.flow_map.FlowMapPrior. The lens-parameter steps are unaffected.

    The lens parameters are updated in one of two ways (`param_step`):
      - 'direct' (default): three steps per iteration. After the two source steps, phi is
        drawn from its conditional p(phi | x, y) ∝ p(y | x, phi) p(phi) by Langevin with the
        prior score, as in GibbsDDRM. The lens prior is a whitened Gaussian / uniform, so
        nothing is gained by splitting it off, and the split's coupling N(z_u; u, rho^2)
        limits each iteration to a move of about rho in the weakly constrained directions.
      - 'split': PRISM's four steps, Langevin on the coupled likelihood then an exact
        proximal draw from the prior, with rho from annealing_scheduler_config.param.
"""

import torch
import tqdm

from interpolants import get_interpolant
from utils.prior import prior_posterior_sample_whitened, prior_unwhiten

from . import BaseSampler
from .flow import StochasticInterpolantSampler
from .flow_map import FlowMapPrior
from .langevin_dynamics import LangevinDynamics
from .lens_conditional import LensConditionalSampler
from .param_init import LensParamInitializer
from .scheduler import get_exponential_decay_scheduler


class BlindFlowSGS(BaseSampler):
    def __init__(
        self,
        img_shape,
        model,
        forward_operator,
        annealing_scheduler_config,
        interpolant_config,
        lgvd_config,
        prior=None,
        param_dim=12,
        sde=True,
        correct_timestep=True,
        prior_step='flow',
        accelerate=None,
        acc_model=None,
        acc_steps=1,
        lens_source='sample',
        param_step='direct',
        param_rho_window=None,
        lens_conditional=None,
        device='cuda',
        **kwargs
    ):
        super(BlindFlowSGS, self).__init__(img_shape, model, forward_operator, device=device)
        self.model.eval().requires_grad_(False)

        num_steps = annealing_scheduler_config['num_steps']
        self.img_rhos = get_exponential_decay_scheduler(num_steps=num_steps, **annealing_scheduler_config['img'])

        if param_step not in ('direct', 'split'):
            raise ValueError(f'Unknown param_step: {param_step}.')
        self.param_step = param_step
        # Lens steps run only while rho_image lies in this window (GibbsDDRM's sigma_window):
        # early on the source is mostly noise and would pull phi toward a wrong lens. None: always.
        self.param_rho_window = None if param_rho_window is None else tuple(float(r) for r in param_rho_window)
        # By default the forward-model parameters are NOT annealed: rho is constant, so the
        # split-Gibbs coupling (u - u_hat)/rho^2 keeps the same stiffness from the first
        # iteration to the last. Giving rho_max / rho_min / alpha instead anneals it like the
        # image rho, loose early (so chains can leave a wrong lens mode) and tight late.
        param_annealing = annealing_scheduler_config['param']
        if 'rho_max' in param_annealing:
            self.param_rhos = get_exponential_decay_scheduler(
                num_steps=num_steps, rho_max=param_annealing['rho_max'], rho_min=param_annealing['rho_min'],
                alpha=param_annealing['alpha'])
        else:
            self.param_rhos = [float(param_annealing['rho'])] * num_steps

        # The interpolant replaces PRISM's diffusion Scheduler: warm-starting the reverse
        # integration at noise level rho is t_from_rho here, where PRISM uses
        # Scheduler.get_partial_scheduler.
        interpolant_config = dict(interpolant_config)
        self.adaptive_shift = interpolant_config.pop('adaptive_shift', False)
        self.interpolant = get_interpolant(**interpolant_config)
        self.reverse_sampler = StochasticInterpolantSampler(self.interpolant, adaptive_shift=self.adaptive_shift)
        self.sde = sde
        self.correct_timestep = correct_timestep
        self.flow_prior = FlowMapPrior(
            self.model, self.interpolant, self.reverse_sampler, prior_step=prior_step,
            accelerate=accelerate, acc_model=acc_model, acc_steps=acc_steps,
            rho_floor=annealing_scheduler_config['img']['rho_min'], sde=sde, correct_timestep=correct_timestep,
        )

        # What the lens-parameter step conditions on: the source sample from the prior step
        # ('sample'), or the posterior mean E[x0 | z] of the likelihood-step output at noise
        # level rho ('denoised'), which is far less noisy while rho is large (as in GibbsDDRM).
        if lens_source not in ('sample', 'denoised'):
            raise ValueError(f'Unknown lens_source: {lens_source}.')
        if lens_source == 'denoised' and prior_step != 'flow':
            raise ValueError("lens_source='denoised' needs the velocity model (prior_step='flow'); "
                             "set lens_source=sample for a map prior.")
        self.lens_source = lens_source

        self.use_lgvd_img = bool(lgvd_config['img'].get('lgvd', False))
        self.img_lgvd = LangevinDynamics(tau=lgvd_config['tau'], **lgvd_config['img'])
        self.tau = lgvd_config['tau']
        # Extra lens draws from p(lens | source, y) per joint sample (see samplers.lens_conditional).
        self.lens_conditional = LensConditionalSampler(tau=self.tau, **(lens_conditional or {}))
        self.param_lgvd = LangevinDynamics(tau=lgvd_config['tau'], **lgvd_config['param'])
        # Without a prior the parameters are still sampled in whitened space, with an
        # identity whitening and no bounds, so the two paths share one code path.
        self.prior = prior if prior is not None else [{'type': 'flat'}] * param_dim
        self.param_dim = len(self.prior)
        # Parameter initialization: a prior draw (see samplers.param_init).
        self.param_initializer = LensParamInitializer(self.prior, device=device)

    @torch.no_grad()
    def _denoise(self, z, rho):
        """E[x0 | z] for z = x0 + rho * noise: x_t = alpha(t) z at t = t_from_rho(rho), then one
        velocity evaluation, x0 = (x_t - sigma(t) eps) / alpha(t) with eps from the velocity."""
        t = self.interpolant.t_from_rho(rho)
        alpha, sigma, dalpha, dsigma = self.interpolant.coeffs(t)
        x_t = z * alpha
        v = self.model(x_t, torch.full([z.shape[0]], sigma, device=z.device))
        # v = dalpha x0 + dsigma eps and x_t = alpha x0 + sigma eps, solved for x0.
        return (dsigma * x_t - sigma * v) / (alpha * dsigma - sigma * dalpha)

    def __call__(self, measurement, num_samples=1, verbose=True, inspect_trajectory=False, **kwargs):
        num_steps = len(self.img_rhos)
        pbar = tqdm.trange(num_steps) if verbose else range(num_steps)

        # 0. Initial samples. Parameters are carried in whitened space (see utils.prior)
        # and only mapped back to physical units where the simulator needs them.
        x = torch.randn(num_samples, *self.img_shape, device=self.device)
        u, phi = self.param_initializer(measurement, num_samples)
        x_list, phi_list = [x.clone()], [phi.clone()]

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

            # 2. Image prior step (partial reverse flow from noise level rho_image, or a flow map).
            with torch.no_grad():
                x = self.flow_prior(z_x, rho_image)

            update_lens = self.param_rho_window is None or (
                self.param_rho_window[0] <= rho_image <= self.param_rho_window[1])
            if update_lens:
                x_lens = self._denoise(z_x, rho_image) if self.lens_source == 'denoised' else x
                if self.param_step == 'direct':
                    # 3. Lens step: Langevin on p(phi | x, y) with the prior score, no split.
                    u = self.param_lgvd.sample_params_ula(
                        u, self.forward_operator, x_lens, measurement, ratio, prior_specs=self.prior
                    )
                else:
                    # 3. Parameter likelihood step (Langevin dynamics on phi with the source fixed).
                    z_u = self.param_lgvd.sample_params(
                        u, self.forward_operator, x_lens, measurement, rho_param, ratio, prior_specs=self.prior
                    )
                    # 4. Parameter prior step (split-Gibbs proximal against the prior).
                    u = prior_posterior_sample_whitened(z_u, self.prior, rho_param)
                phi = prior_unwhiten(u, self.prior)

            with torch.no_grad():
                if verbose:
                    loss = self.forward_operator.loss_blind(
                        self.forward_operator.unnormalize(x), phi, measurement
                    )
                    pbar.set_description(f'[BlindFlowSGS] Avg. Error: {loss.sqrt().mean().cpu().item():.5e}')

            if inspect_trajectory:
                x_list.append(x.clone())
                phi_list.append(phi.clone())

        outputs = {
            'samples': x,
            'samples_lens_mass': phi[:, :5].contiguous(),
        }
        if self.param_dim >= 12:
            outputs['samples_lens_light'] = phi[:, 5:12].contiguous()
        if inspect_trajectory:
            outputs['x_list'] = torch.stack(x_list, dim=0)
            outputs['phi_list'] = torch.stack(phi_list, dim=0)
        return self.lens_conditional(outputs, self.forward_operator, measurement, self.prior)
