import math

import numpy as np
import torch

from .base import BaseInterpolant


class SBDMVPInterpolant(BaseInterpolant):
    """VP-SDE interpolant.

    beta(t)  = beta_min + (beta_max - beta_min) * t
    B(t)     = beta_min*t + 0.5*(beta_max - beta_min)*t^2
    alpha(t) = exp(-B(t)/2)
    sigma(t) = sqrt(1 - exp(-B(t)))
    """

    def __init__(self, num_steps=32, beta_min=0.1, beta_max=20.0, epsilon_t=1e-5, diffusion_coeff='kl', **kwargs):
        super().__init__(num_steps, epsilon_t, diffusion_coeff)
        self.beta_min = beta_min
        self.beta_max = beta_max

    def beta(self, t):
        return self.beta_min + (self.beta_max - self.beta_min) * t

    def _B(self, t):
        return self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t ** 2

    def alpha(self, t):
        if isinstance(t, torch.Tensor):
            return torch.exp(-0.5 * self._B(t))
        return math.exp(-0.5 * self._B(t))

    def sigma(self, t):
        if isinstance(t, torch.Tensor):
            return (1.0 - torch.exp(-self._B(t))).clamp(min=1e-10).sqrt()
        return math.sqrt(max(1.0 - math.exp(-self._B(t)), 1e-10))

    def dalpha(self, t):
        return -0.5 * self.beta(t) * self.alpha(t)

    def dsigma(self, t):
        alpha_t = self.alpha(t)
        sigma_t = self.sigma(t)
        if isinstance(t, torch.Tensor):
            return 0.5 * self.beta(t) * alpha_t ** 2 / (sigma_t + 1e-10)
        return 0.5 * self.beta(t) * alpha_t ** 2 / (sigma_t + 1e-10)

    def alpha_sigma_from_rho(self, rho):
        # rho = sigma/alpha = sqrt(exp(B)-1)  →  B = log(1+rho^2)
        # alpha = 1/sqrt(1+rho^2),  sigma = rho/sqrt(1+rho^2)
        if isinstance(rho, torch.Tensor):
            denom = (1.0 + rho ** 2).sqrt()
            return 1.0 / denom, rho / denom
        denom = math.sqrt(1.0 + rho ** 2)
        return 1.0 / denom, rho / denom

    def t_from_rho(self, rho):
        # Solve: 0.5*(beta_max-beta_min)*t^2 + beta_min*t - log(1+rho^2) = 0
        B_star = np.log(1.0 + rho ** 2)
        a = 0.5 * (self.beta_max - self.beta_min)
        b = self.beta_min
        c = -B_star
        discriminant = np.maximum(b ** 2 - 4 * a * c, 0.0)
        return (-b + np.sqrt(discriminant)) / (2.0 * a)

    def score_from_velocity(self, v, x, t):
        # CLAUDE.md: s = -(2/beta_t)*v - x
        if isinstance(t, torch.Tensor):
            beta_t = self.beta(t).clamp(min=1e-8)
        else:
            beta_t = max(self.beta(t), 1e-8)
        return -(2.0 / beta_t) * v - x
    