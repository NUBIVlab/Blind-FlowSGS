import torch

from .base import BaseInterpolant


class LinearInterpolant(BaseInterpolant):
    """alpha_t = 1-t,  sigma_t = t.

    alpha_sigma_from_rho: alpha = 1/(1+rho), sigma = rho/(1+rho)
    t_star = rho / (1 + rho)
    score: s = -((1-t)*v + x) / t
    w_kl:  w = 2t / (1-t)
    """

    def alpha(self, t):
        return 1.0 - t

    def sigma(self, t):
        return t

    def dalpha(self, t):
        if isinstance(t, torch.Tensor):
            return torch.full_like(t, -1.0)
        return -1.0

    def dsigma(self, t):
        if isinstance(t, torch.Tensor):
            return torch.ones_like(t)
        return 1.0

    def alpha_sigma_from_rho(self, rho):
        alpha = 1.0 / (1.0 + rho)
        sigma = rho / (1.0 + rho)
        return alpha, sigma

    def t_from_rho(self, rho):
        return rho / (1.0 + rho)

    def score_from_velocity(self, v, x, t):
        # Simplified from general formula: s = -((1-t)*v + x) / t
        t_safe = max(t, 1e-8) if isinstance(t, float) else t.clamp(min=1e-8)
        return -((1.0 - t_safe) * v + x) / t_safe

    def w_kl(self, t):
        # 2t / (1-t)
        t_safe = max(t, 1e-8) if isinstance(t, float) else t.clamp(min=1e-8)
        one_minus_t = max(1.0 - t_safe, 1e-8) if isinstance(t_safe, float) else (1.0 - t_safe).clamp(min=1e-8)
        return 2.0 * t_safe / one_minus_t