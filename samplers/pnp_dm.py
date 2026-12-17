"""
    Principled Probabilistic Imaging using Diffusion Models as Plug-and-Play Priors.
    Adpated from https://github.com/devzhk/InverseBench/blob/main/algo/pnpdm.py.
    Official implementation: https://github.com/zihuiwu/PnP-DM-public.
"""

import torch
import tqdm

from . import BaseSampler
from .diffusion import ReverseSampler
from .langevin_dynamics import LangevinDynamics
from .scheduler import Scheduler, get_exponential_decay_scheduler


class PnPDM(BaseSampler):
    def __init__(self, img_shape, model, forward_operator, annealing_scheduler_config, diffusion_scheduler_config, lgvd_config, **kwargs):
        super(PnPDM, self).__init__(img_shape, model, forward_operator)
        self.model.eval().requires_grad_(False)

        self.annealing_rhos = get_exponential_decay_scheduler(**annealing_scheduler_config)
        self.base_diffusion_scheduler = Scheduler(**diffusion_scheduler_config)
        self.diffusion_scheduler_config = diffusion_scheduler_config
        self.lgvd = LangevinDynamics(**lgvd_config)
        self.lgvd_config = lgvd_config
        
    def __call__(self, measurement, num_samples=1, verbose=True, inspect_trajectory=False, **kwargs):

        x = torch.randn(num_samples, *self.img_shape, device=self.device)
        num_steps = len(self.annealing_rhos)
        pbar = tqdm.trange(num_steps) if verbose else range(num_steps)
        x_list, z_list = [x.clone()], []
        
        for step in pbar:
            rho = self.annealing_rhos[step]
            
            # 1. Langevin dynamics.
            if self.lgvd_config.lgvd:
                z = self.lgvd.sample(x, self.forward_operator, measurement, rho, step / num_steps)
            else:
                z = self.forward_operator.proximal_generator(x, measurement, self.lgvd_config.tau, rho)

            # 2. Reverse diffusion.
            diffusion_scheduler = Scheduler.get_partial_scheduler(self.base_diffusion_scheduler, rho)
            sampler = ReverseSampler(diffusion_scheduler)
            with torch.no_grad():
                x = sampler.sample(self.model, z, SDE=True, verbose=False)
                
                if verbose:
                    loss = self.forward_operator.loss(self.forward_operator.unnormalize(x), measurement)
                    pbar.set_description(f'[PnP-DM] Avg. Error: {loss.sqrt().mean().cpu().item():.5e}')
                    
            if inspect_trajectory:
                x_list.append(x.clone())
                z_list.append(z.clone())
                
        outputs = {'samples': x}                  
        if inspect_trajectory:
            outputs['x_list'] = torch.stack(x_list, dim=0)
            outputs['z_list'] = torch.stack(z_list, dim=0)
        return outputs

