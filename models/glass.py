"""
    GLASS conditional drift -- the analytical teacher for MFM distillation.

    "GLASS Flows: Transition Sampling for Alignment of Flow and Diffusion Models"
    (Holderrieth et al., 2025, arXiv:2509.25170), as used by the teacher-supervised MFM
    objectives.

    When the noise endpoint is Gaussian, the drift of the inner interpolant conditioned on an
    outer state -- `b_bar_s(x_s; t, x_t) = E[dx_s/ds | x_s, x_t]` -- is available in closed
    form from the *pretrained unconditional* velocity model, with no extra training. That is
    what lets `MFMLoss(distillation=True)` replace its bootstrap targets with fixed ones.

    Ported from `extract_posterior_velocity` in the official implementation
    (adh1s/mfm, `src/mfm/losses/losses.py`) rather than rederived from the paper, which
    defines neither `t*` nor the sufficient statistic `S`, and whose teacher drift formula
    carries a typo (`w3'(s)` for `w3(s)`).

    The reference uses the paper's time direction, where `tau = 1` is data, while this codebase
    puts data at `t = 0`. Both name the data endpoint `x_1`,
    so the translation is exactly `tau = 1 - t` on every time, plus a sign flip on every
    d/d(time) quantity. The formula itself is evaluated verbatim in the reference's convention
    so that it can be diffed against the source line by line; conversion happens only at the
    boundary.

    Note the reference's `denom = t^2 (1-s)^2 + (1-t)^2 s^2` is the numerator of `mu^T Sigma^-1
    mu` for a *diagonal* `Sigma`, i.e. the official implementation fixes GLASS's free
    correlation at `rho = 0` (independent couplings). This module does the same.
"""

import torch

from interpolants import get_interpolant


class GLASSTeacher:
    """Analytical conditional drift `b_bar_s(x_s; t, x_t)`, computed from a frozen flow model.

        Callable with the signature `MFMLoss` expects of `teacher_drift`, and returns a target
        directly comparable to the interpolant derivative `dx_s` it replaces.

        Parameters:
            model (torch.nn.Module): frozen *velocity* model, called as `model(x, sigma(t))`
                exactly as `StochasticInterpolantSampler` calls it.
            schedule (str): interpolant schedule; must match the one the model was trained with.
            eps (float): floor on the denominator, as in the reference.
    """

    def __init__(self, model, schedule='linear', eps=1e-6):
        self.model = model
        self.interpolant = get_interpolant(schedule)
        self.eps = eps

    @staticmethod
    def _as_shape(v, x):
        """Broadcast a scalar / 0-D / batch-length time to `x`'s shape (reference's helper)."""
        v = torch.as_tensor(v, device=x.device, dtype=x.dtype)
        if v.ndim == 0:
            v = v.reshape(1)
        if v.shape[0] == 1 and x.shape[0] > 1:
            v = v.expand(x.shape[0])
        return v.reshape(-1, *([1] * (x.ndim - 1)))

    @torch.no_grad()
    def __call__(self, x_s, s, t, x_t):
        """Conditional drift of the inner path at `s`, given the outer context `(t, x_t)`.

            Parameters:
                x_s (torch.Tensor): inner interpolant state, shape (batch, ...).
                s (torch.Tensor): inner time, shape (batch,), in codebase convention.
                t (torch.Tensor): outer context time, shape (batch,).
                x_t (torch.Tensor): outer conditioning state, shape (batch, ...).
            Returns:
                torch.Tensor: `E[dx_s/ds | x_s, x_t]`, same shape as `x_s`.
        """
        # Codebase (data at t=0) -> reference (data at tau=1).
        tau_s = 1.0 - self._as_shape(s, x_s)
        tau_t = 1.0 - self._as_shape(t, x_t)
        Is, xt_cond = x_s, x_t

        # --- verbatim from `extract_posterior_velocity`, in the reference's convention ---
        one_minus_s = 1 - tau_s
        denom = (tau_t ** 2 * one_minus_s ** 2 + (1 - tau_t) ** 2 * tau_s ** 2).clamp_min(self.eps)
        P_norm = (1 - tau_t) ** 2 / denom
        sqrt_P_norm = torch.sqrt(P_norm)

        tau_star = 1 / (1 + one_minus_s * sqrt_P_norm)

        coeff_cond = tau_star * one_minus_s ** 2 * tau_t / denom
        coeff_Is = tau_star * tau_s * P_norm
        x_star = coeff_cond * xt_cond + coeff_Is * Is

        # The reference's teacher returns d/d(tau); ours returns d/d(t). Same state, opposite
        # direction, so negate -- and label the time in our convention before calling.
        t_star = 1.0 - tau_star
        v_star = -self.model(x_star, self.interpolant.sigma(t_star.reshape(-1)))

        term2 = tau_star * sqrt_P_norm * v_star
        diff_div_x = ((1 - tau_t) ** 2 * (1 + tau_s) - tau_t ** 2 * one_minus_s) / denom
        B_minus_1_div_x = (diff_div_x - (P_norm + sqrt_P_norm)) / (1 + one_minus_s * sqrt_P_norm)
        A_div_x = tau_star * one_minus_s * tau_t / denom
        term1 = A_div_x * xt_cond + B_minus_1_div_x * Is
        drift_tau = term1 + term2
        # --- end verbatim ---

        return -drift_tau           # d/d(tau) -> d/d(s)
