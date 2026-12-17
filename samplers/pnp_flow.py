"""
    PnP-Flow: Plug-and-Play Image Restoration with Flow Matching.
    Official implementation: https://github.com/annegnx/PnP-Flow.
"""

from typing import List, Optional

import numpy as np
import torch
import tqdm

from interpolants import *

from . import BaseSampler


class PnPFlow(BaseSampler):
    def __init__(self, img_shape, model, forward_operator, interpolant_config, alpha, **kwargs):
        super(PnPFlow, self).__init__(img_shape, model, forward_operator, **kwargs)
        self.interpolant = get_interpolant(**interpolant_config)
        self.alpha = alpha

    def __call__(self, measurement, num_samples=1, verbose=True, **kwargs):
        
        x = torch.randn(num_samples, *self.img_shape, device=self.device)
        ts = torch.linspace(1.0 - self.interpolant.epsilon_t, self.interpolant.epsilon_t, self.interpolant.num_steps+1, device=self.device)
        pbar = tqdm.trange(self.interpolant.num_steps) if verbose else range(self.interpolant.num_steps)
        
        for idx in pbar:
            t_val = ts[idx]
            t = torch.full([num_samples, 1, 1, 1], t_val, device=x.device)
            sigma_t = self.interpolant.sigma(t)
            
            # 1. Gradient step on the data-fidelity term.
            grad, loss = self.forward_operator.gradient(x, measurement, return_loss=True)
            gamma = 0.5 * t_val ** self.alpha
            z = x - gamma * grad

            # 2. Linear interpolation.
            z = (1 - t_val) * z + t_val * torch.randn_like(z)
                
            # 3. Denoise with flow model.
            with torch.no_grad():
                v = self.model(z, sigma_t.flatten())
                x = z - t_val * v
                
                if verbose:
                    pbar.set_description(f'[PnP-Flow] Avg. Error: {loss.sqrt().mean().cpu().item():.5e}')

        return {'samples': x}

    