"""
    FlowChef: Steering of Rectified Flow Models for Controlled Generations.
    Adapted from https://github.com/FlowDPS-Inverse/FlowDPS/blob/main/sd3_sampler.py.
    Official implementation: https://github.com/FlowChef/flowchef.
"""

from typing import *

import numpy as np
import torch
import tqdm

from interpolants import get_interpolant

from . import BaseSampler


class FlowChef(BaseSampler):
    def __init__(self, img_shape, model, forward_operator, interpolant_config, step_size, **kwargs):
        super().__init__(img_shape, model, forward_operator, **kwargs)
        self.step_size = step_size
        self.interpolant = get_interpolant(**interpolant_config)

    def data_consistency(self, x0t: torch.Tensor, measurement: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x0t = x0t.requires_grad_(True)
        x_phys = self.forward_operator.unnormalize(x0t)
        loss = self.forward_operator.loss(x_phys, measurement).sum()
        grad = torch.autograd.grad(loss, x0t)[0].half()
        return grad.detach(), loss.detach()

    def __call__(self, num_samples: int, measurement: torch.Tensor, verbose: bool = True, **kwargs):
        x = torch.randn(num_samples, *self.img_shape, device=self.device)
        eps = self.interpolant.epsilon_t
        ts = torch.linspace(1.0 - eps, eps, self.interpolant.num_steps + 1, device=self.device)

        pbar = tqdm.trange(self.interpolant.num_steps) if verbose else range(self.interpolant.num_steps)
        for i in pbar:
            t_val = ts[i]
            t = torch.full([x.shape[0], 1, 1, 1], t_val, device=x.device)
            _, sigma, _, _ = self.interpolant.coeffs(t)

            with torch.no_grad():
                v = self.model(x, sigma.flatten())

            sigma_next = self.interpolant.sigma(ts[i + 1]) if i + 1 < self.interpolant.num_steps else 0.0

            x0t = x - sigma * v
            x1t = x + (1 - sigma) * v
            delta = sigma - sigma_next

            if i < self.interpolant.num_steps:
                grad, loss = self.data_consistency(x0t, measurement)

            x = x0t + (sigma - delta) * (x1t - x0t) - self.step_size * grad

            if verbose:
                pbar.set_description(f'[FlowChef] Avg. Error: {(loss/np.prod(self.img_shape)/x.shape[0]).sqrt().mean().cpu().item():.5e}')

        return {'samples': x}
