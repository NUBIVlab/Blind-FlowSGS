"""
    FlowSGS.
"""

from typing import Dict

import torch
import tqdm

from interpolants import *

from . import BaseSampler
from .flow import StochasticInterpolantSampler
from .flow_map import FlowMapPrior
from .langevin_dynamics import LangevinDynamics
from .scheduler import get_exponential_decay_scheduler


class FlowSGS(BaseSampler):
    """Split Gibbs sampler with a stochastic interpolant prior.

        The prior step is chosen by `prior_step` ('flow' or 'mfm') and can be accelerated
        with a flow map while rho anneals (`accelerate`); see `samplers.flow_map.FlowMapPrior`.
    """
    def __init__(self, img_shape, model, forward_operator, annealing_scheduler_config, interpolant_config, lgvd_config,
                 sde=True, correct_timestep=True, prior_step='flow', accelerate=None, acc_model=None, acc_steps=1, **kwargs):
        super(FlowSGS, self).__init__(img_shape, model, forward_operator, **kwargs)

        interpolant_config = dict(interpolant_config)
        self.adaptive_shift = interpolant_config.pop('adaptive_shift', False)
        self.annealing_rhos = get_exponential_decay_scheduler(**annealing_scheduler_config)
        self.interpolant = get_interpolant(**interpolant_config)
        self.lgvd = LangevinDynamics(**lgvd_config)
        self.reverse_sampler = StochasticInterpolantSampler(self.interpolant, adaptive_shift=self.adaptive_shift)
        self.lgvd_config = lgvd_config
        self.sde = sde
        self.correct_timestep = correct_timestep
        self.flow_prior = FlowMapPrior(
            model, self.interpolant, self.reverse_sampler, prior_step=prior_step,
            accelerate=accelerate, acc_model=acc_model, acc_steps=acc_steps,
            rho_floor=annealing_scheduler_config['rho_min'], sde=sde, correct_timestep=correct_timestep,
        )
        
    def __call__(self, measurement, num_samples=1, verbose=True, inspect_trajectory=False, **kwargs) -> Dict[str, torch.Tensor]:

        x = torch.randn(num_samples, *self.img_shape, device=self.device)
        num_steps = len(self.annealing_rhos)
        pbar = tqdm.trange(num_steps) if verbose else range(num_steps)
        x_list, z_list = [x.clone()], []
        
        for step in pbar:
            rho = self.annealing_rhos[step]
            
            # 1. Likelihood step.
            if self.lgvd_config.lgvd:
                z = self.lgvd.sample(x, self.forward_operator, measurement, rho, step / num_steps)
            else:
                z = self.forward_operator.proximal_generator(x, measurement, self.lgvd_config.tau, rho)

            # 2. Reverse sampling.
            with torch.no_grad():
                x = self.flow_prior(z, rho)
                
                if verbose:
                    loss = self.forward_operator.loss(self.forward_operator.unnormalize(x), measurement)
                    loss = (loss / num_samples).sqrt().mean().cpu().item()
                    pbar.set_description(f'[FlowSGS] Avg. Error: {loss:.5e}')
                    
            if inspect_trajectory:
                x_list.append(x.clone())
                z_list.append(z.clone())
                
        outputs = {'samples': x}                  
        if inspect_trajectory:
            outputs['x_list'] = torch.stack(x_list, dim=0)
            outputs['z_list'] = torch.stack(z_list, dim=0)
        return outputs

    