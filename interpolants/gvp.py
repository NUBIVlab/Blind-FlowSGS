import math

import numpy as np
import torch

from .base import BaseInterpolant


class GVPInterpolant(BaseInterpolant):
    """Generalized VP: alpha_t = cos(pi*t/2),  sigma_t = sin(pi*t/2)."""

    def alpha(self, t):
        if isinstance(t, torch.Tensor):
            return torch.cos(math.pi * t / 2.0)
        return math.cos(math.pi * t / 2.0)

    def sigma(self, t):
        if isinstance(t, torch.Tensor):
            return torch.sin(math.pi * t / 2.0)
        return math.sin(math.pi * t / 2.0)

    def dalpha(self, t):
        if isinstance(t, torch.Tensor):
            return -math.pi / 2.0 * torch.sin(math.pi * t / 2.0)
        return -math.pi / 2.0 * math.sin(math.pi * t / 2.0)

    def dsigma(self, t):
        if isinstance(t, torch.Tensor):
            return math.pi / 2.0 * torch.cos(math.pi * t / 2.0)
        return math.pi / 2.0 * math.cos(math.pi * t / 2.0)

    def alpha_sigma_from_rho(self, rho):
        # rho = tan(pi*t/2)  →  t = (2/pi)*arctan(rho)
        t = 2.0 / torch.pi * torch.atan(rho)
        return torch.cos(torch.pi * t / 2.0), torch.sin(torch.pi * t / 2.0)

    def t_from_rho(self, rho):
        return 2.0 / np.pi * np.arctan(rho)
   

    def score_from_velocity(self, v, x, t):
        t_safe = max(t, 1e-8) if isinstance(t, float) else t.clamp(min=1e-8)
        alpha, sigma, dalpha, dsigma = self.coeffs(t_safe)
        gamma = dalpha * sigma - alpha * dsigma  # = -pi/2 (constant)
        return (alpha * v - dalpha * x) / (sigma * gamma + 1e-8)