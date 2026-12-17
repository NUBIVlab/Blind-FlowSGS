"""
    Improving diffusion inverse problem solving with decoupled noise annealing.
    Adpated from https://github.com/devzhk/InverseBench/blob/main/algo/daps.py.
    Official implementation: https://github.com/zhangbingliang2019/DAPS.
"""

import torch
import tqdm

from . import BaseSampler
from .diffusion import ReverseSampler
from .langevin_dynamics import LangevinDynamics
from .scheduler import Scheduler


class DAPS(BaseSampler):
    def __init__(self, img_shape, model, forward_operator, annealing_scheduler_config, diffusion_scheduler_config, lgvd_config, **kwargs):
        super(DAPS, self).__init__(img_shape, model, forward_operator, **kwargs)
        self.model.eval().requires_grad_(False)
        self.annealing_scheduler = Scheduler(**annealing_scheduler_config)
        self.diffusion_scheduler_config = diffusion_scheduler_config
        self.lgvd_config = lgvd_config
        self.lgvd = LangevinDynamics(**lgvd_config)

    
    def __call__(self, measurement, num_samples=1, verbose=True, **kwargs):
        """Samples using the DAPS method.

            Parameters:
                operator (nn.Module): Operator module.
                measurement (torch.Tensor): Measurement tensor.
                evaluator (Evaluator): Evaluation function.
                record (bool): Whether to record the trajectory.
                verbose (bool): Whether to display progress bar.
                **kwargs:
                    gt (torch.Tensor): reference ground truth data, only for evaluation

            Returns:
                torch.Tensor: The final sampled state.
        """
        pbar = tqdm.trange(self.annealing_scheduler.num_steps) if verbose else range(self.annealing_scheduler.num_steps)
        xt = torch.randn(num_samples, *self.img_shape, device=self.device) * self.annealing_scheduler.sigma_max
        
        for step in pbar:
            sigma = self.annealing_scheduler.sigma_steps[step]
            # 1. Reverse diffusion.
            diffusion_scheduler = Scheduler(**self.diffusion_scheduler_config, sigma_max=sigma)
            sampler = ReverseSampler(diffusion_scheduler)
            with torch.no_grad():
                x0hat = sampler.sample(self.model, xt, SDE=False, verbose=False)

            # 2. Likelihood step: Langevin dynamics, or the exact Gaussian draw of the same target
            # (x0hat as the prior mean with std sigma) via the exact proximal solver.
            if self.lgvd_config.get('lgvd', True):
                x0y = self.lgvd.sample(x0hat, self.forward_operator, measurement, sigma, step / self.annealing_scheduler.num_steps)
            else:
                x0y = self.forward_operator.proximal_generator(x0hat, measurement, self.lgvd_config.tau, sigma)
            del x0hat  # release ref so diffusion output can be freed

            # 3. Forward diffusion.
            with torch.no_grad():
                # if step < self.annealing_scheduler.num_steps - 1:
                xt = x0y + torch.randn_like(x0y) * self.annealing_scheduler.sigma_steps[step + 1]
                # else:
                #     xt = x0y
            del x0y

            if verbose:
                loss = self.forward_operator.loss(self.forward_operator.unnormalize(xt), measurement).sqrt().mean()
                pbar.set_description(f'[DAPS] Avg. Error: {loss.sqrt().mean().cpu().item():.5e}')
        del diffusion_scheduler, sampler
        return {'samples': xt}

