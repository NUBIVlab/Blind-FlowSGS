import math
from abc import ABC
from pathlib import Path

import numpy as np
import torch


class BaseInterpolant(ABC):
    """Base class for interpolants."""
    def __init__(self, num_steps=32, epsilon_t=1e-5, diffusion_coeff='kl', eta=0.0, loss_curve=None, schedule=None, **kwargs):
        self.schedule = schedule
        self.epsilon_t = epsilon_t
        self.diffusion_coeff = diffusion_coeff
        self.num_steps = num_steps
        self.eta = float(eta)
        self.loss_curve = loss_curve
        self._loss_table = None
        DIFFUSION_COEFFICIENTS = {
            'sigma': self.w_sigma,
            'sin2': self.w_sin2,
            'kl': self.w_kl_regularized,
            'zero': self.w_zero,
        }
        self.wt = DIFFUSION_COEFFICIENTS[diffusion_coeff]

    def coeffs(self, t):
        """Return (alpha, sigma, dalpha, dsigma) at time t."""
        return self.alpha(t), self.sigma(t), self.dalpha(t), self.dsigma(t)

    def alpha_sigma_from_rho(self, rho):
        raise NotImplementedError

    def t_from_rho(self, rho):
        raise NotImplementedError

    def score_from_velocity(self, v, x, t):
        alpha, sigma, dalpha, dsigma = self.coeffs(t)
        gamma = dalpha * sigma - alpha * dsigma
        return (alpha * v - dalpha * x) / (sigma * gamma)
    
    def get_partial_interpolant(self, rho):
        raise NotImplementedError
    
    def w_sigma(self, t):
        """w = sigma_t  (cancels singularity at t=0)."""
        return self.sigma(t)

    def w_sin2(self, t):
        """w = sin^2(pi*t)  (smooth at both endpoints)."""
        if isinstance(t, torch.Tensor):
            return torch.sin(math.pi * t) ** 2
        return math.sin(math.pi * t) ** 2

    def w_kl(self, t):
        """KL-optimal: w = 2*(dsigma*sigma - dalpha*sigma^2/alpha)."""
        alpha, sigma, dalpha, dsigma = self.coeffs(t)
        if isinstance(alpha, torch.Tensor):
            return 2.0 * (dsigma * sigma - dalpha * sigma ** 2 / (alpha.clamp(min=1e-8)))
        return 2.0 * (dsigma * sigma - dalpha * sigma ** 2 / (alpha + 1e-8))
    
    def w_kl_regularized(self, t):
        """`w_kl` with the SiT regularization (Ma et al., Eq. 14):

            w^{KL,eta} = w^KL * sqrt( L_t / (L_t + 2*eta*(w^KL)^2) )

            `w_kl` diverges where alpha_t -> 0 (t -> 1, the noise end), which makes the reverse
            SDE stiff on a uniform grid. The factor leaves w untouched where w is small and caps
            it at sqrt(L_t / 2*eta) where it blows up, since L_t plateaus at the target variance
            as t -> 1. `eta = 0` returns w_kl unchanged, so it is the exact previous behaviour.

            `L_t` is the velocity loss at time t (`models.loss.VelocityLoss` with t fixed),
            supplied through `loss_curve` as an .npy array whose first two columns are
            (t, L_t), ascending in t and dense near t = 1.
        """
        w = self.w_kl(t)
        if self.eta == 0.0:
            return w
        loss_t = self.velocity_loss(t)
        if isinstance(w, torch.Tensor):
            return w * torch.sqrt(loss_t / (loss_t + 2.0 * self.eta * w ** 2))
        return w * math.sqrt(loss_t / (loss_t + 2.0 * self.eta * w ** 2))

    def resolve_loss_curve(self):
        """Path of the measured (t, L_t) curve, found automatically when not given.

            `compute_velocity_loss.py` writes the curve next to the checkpoint it describes, as
            `saved_models/<type>/<data>/<model>/velocity_loss_<schedule>_<epochs>epochs.npy`, so
            a single trained model needs no path in the config. Resolution is relative to the
            repository, not the working directory, so notebooks resolve it too. With several
            curves present the choice is ambiguous -- the right one is the checkpoint being
            sampled, which the interpolant cannot know -- so they are listed instead of guessed.
        """
        if self.loss_curve is not None:
            return Path(self.loss_curve)
        pattern = f"velocity_loss_{self.schedule or '*'}_*epochs.npy"
        matches = sorted((Path(__file__).resolve().parents[1] / 'saved_models').glob(f'*/*/*/{pattern}'))
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise FileNotFoundError(
                f'{type(self).__name__}: eta={self.eta} regularizes the KL diffusion coefficient '
                f'with L_t, but no curve matching "{pattern}" was found under saved_models/. '
                'Run `python compute_velocity_loss.py` for the checkpoint you are sampling, '
                'or set `interpolant_config.loss_curve`. Use eta=0 for the unregularized coefficient.'
            )
        listed = '\n  '.join(str(m) for m in matches)
        raise ValueError(
            f'{type(self).__name__}: {len(matches)} velocity-loss curves match "{pattern}"; set '
            f'`interpolant_config.loss_curve` to the one for the checkpoint being sampled:\n  {listed}'
        )

    def velocity_loss(self, t):
        """`L_t` read off the cached curve, linearly interpolated in t."""
        if self._loss_table is None:
            table = np.load(self.resolve_loss_curve())
            order = np.argsort(table[:, 0])
            self._loss_table = (torch.as_tensor(table[order, 0], dtype=torch.float32),
                                torch.as_tensor(table[order, 1], dtype=torch.float32))
        ts, losses = self._loss_table
        query = torch.as_tensor(t, dtype=torch.float32)
        if ts.device != query.device:
            ts, losses = ts.to(query.device), losses.to(query.device)
            self._loss_table = (ts, losses)
        flat = query.reshape(-1)
        idx = torch.searchsorted(ts, flat.contiguous()).clamp(1, len(ts) - 1)
        t0, t1 = ts[idx - 1], ts[idx]
        l0, l1 = losses[idx - 1], losses[idx]
        frac = ((flat - t0) / (t1 - t0).clamp(min=1e-12)).clamp(0.0, 1.0)
        out = (l0 + frac * (l1 - l0)).reshape(query.shape)
        return out if isinstance(t, torch.Tensor) else float(out)

    def w_zero(self, t):
        return 0.0
