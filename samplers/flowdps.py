"""
    FlowDPS: Flow-Driven Posterior Sampling for Inverse Problems.
    Adapted from https://github.com/FlowDPS-Inverse/FlowDPS/blob/main/sd3_sampler.py.
"""

import math
from typing import *

import numpy as np
import torch
import tqdm

from interpolants import get_interpolant

from . import BaseSampler


class FlowDPS(BaseSampler):
    def __init__(self, img_shape, model, forward_operator, interpolant_config, num_iters, step_size, **kwargs):
        super().__init__(img_shape, model, forward_operator, **kwargs)
        self.num_iters = num_iters
        self.step_size = step_size
        self.interpolant = get_interpolant(**interpolant_config)

    def data_consistency(self, x0t: torch.Tensor, measurement: torch.Tensor) -> torch.Tensor:
        x0t = x0t.requires_grad_(True)
        for _ in range(self.num_iters):
            x_phys = self.forward_operator.unnormalize(x0t)
            loss = self.forward_operator.loss(x_phys, measurement).sum()
            grad = torch.autograd.grad(loss, x0t)[0].half()
            x0t = x0t - self.step_size * grad
        return x0t.detach(), loss.detach()

    def __call__(self, num_samples: int, measurement: torch.Tensor, verbose: bool=True, **kwargs):
        x = torch.randn(num_samples, *self.img_shape, device=self.device)
        eps = self.interpolant.epsilon_t
        ts = torch.linspace(1.0 - eps, eps, self.interpolant.num_steps + 1, device=self.device)

        pbar = tqdm.trange(self.interpolant.num_steps) if verbose else range(self.interpolant.num_steps)
        for i in pbar:
            t_val = ts[i]
            t = torch.full([x.shape[0], 1, 1, 1], t_val, device=x.device)
            sigma = self.interpolant.sigma(t)
            sigma_next = self.interpolant.sigma(ts[i+1]) if i+1 < self.interpolant.num_steps else 0.0

            with torch.no_grad():
                v = self.model(x, sigma.flatten())

            # Denoising.
            x0t = x - sigma * v
            x1t = x + (1-sigma) * v
            delta = sigma - sigma_next

            if i < self.interpolant.num_steps:
                x0y, loss = self.data_consistency(x0t, measurement)
                x0y = (1-sigma) * x0t + sigma * x0y

            # Renoising.
            noise = math.sqrt(sigma_next) * x1t + math.sqrt(1-sigma_next) * torch.randn_like(x1t)
            x = x0y + (sigma-delta) * (noise - x0y)

            if verbose:
                pbar.set_description(f'[FlowDPS] Avg. Error: {(loss/np.prod(self.img_shape)/x.shape[0]).sqrt().mean().cpu().item():.5e}')

        return {'samples': x}
