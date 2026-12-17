"""Prior specification builders for inverse problems."""

import numpy as np
import torch
from omegaconf import DictConfig


def _float(x, default=np.nan):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def _spec(cfg, name=""):
    """One spec:
        - truncated_log_gaussian : (log_mean, log_std) with (log_min, log_max)
          bounds; the variable itself is stored in linear space.
        - log_gaussian           : (log_mean, log_std) only (linear variable).
        - truncated_gaussian     : (mean, std) with (min, max) bounds.
        - gaussian               : (mean, std) only.
        - uniform                : (min, max) only.
        - flat                   : no prior (fallback only).
    Position angles (name == "phi") use a uniform prior over a single period
    [0, pi), marked periodic so that prior_reflect_whitened wraps them around.
    """
    if name == "phi":
        # An ellipse orientation is pi-periodic: phi and phi + pi describe the same
        # lens. Inferring over the configured [0, 2*pi) makes every angle posterior
        # bimodal and its mean meaningless, so fold the prior to one period. The
        # generator still draws over [0, 2*pi); utils.strong_lensing.fold_angle maps
        # ground truth into the same period for evaluation.
        return {"type": "uniform", "min": 0.0, "max": float(np.pi), "periodic": True}
    has_loggauss = hasattr(cfg, "log_mean") and hasattr(cfg, "log_std")
    if has_loggauss:
        log_mean, log_std = _float(cfg.log_mean), _float(cfg.log_std)
        if hasattr(cfg, "log_min") and hasattr(cfg, "log_max"):
            lmn, lmx = _float(cfg.log_min, -np.inf), _float(cfg.log_max, np.inf)
            return {"type": "truncated_log_gaussian", "log_mean": log_mean, "log_std": log_std,
                    "log_min": lmn, "log_max": lmx,
                    "min": float(np.exp(lmn)), "max": float(np.exp(lmx))}
        return {"type": "log_gaussian", "log_mean": log_mean, "log_std": log_std,
                "min": 0.0, "max": float(np.inf)}
    has_gauss = hasattr(cfg, "mean") and hasattr(cfg, "std")
    has_bounds = hasattr(cfg, "min") and hasattr(cfg, "max")
    if has_gauss and has_bounds:
        lo, hi = _float(cfg.min, -np.inf), _float(cfg.max, np.inf)
        return {"type": "truncated_gaussian", "mean": _float(cfg.mean), "std": _float(cfg.std), "min": lo, "max": hi}
    if has_gauss:
        return {"type": "gaussian", "mean": _float(cfg.mean), "std": _float(cfg.std)}
    if has_bounds:
        lo, hi = _float(cfg.min, 0.0), _float(cfg.max)
        if hi != hi:
            hi = 2.0 * np.pi
        return {"type": "uniform", "min": lo, "max": hi}
    raise ValueError(f"Config needs (mean, std) or (min, max): {cfg}")


IE_PRIOR_MAX = 10.0

# ---------------------------------------------------------------------------
# Structure of the 12-dimensional image-SIE phi vector packed below. These are
# the single source of truth for every place that has to know what a coordinate
# *means* rather than just its prior, e.g. the wrap applied to the periodic
# position angles. Keep them in sync with build_image_sie_prior_specs.
#     phi = [mass.x0, mass.y0, mass.q, mass.phi, mass.Rein,
#            light.x0, light.y0, light.q, light.phi, light.n, light.Re, light.Ie]
# ---------------------------------------------------------------------------
LENS_X_DIMS = (0, 5)       # centroid x, flips sign under x -> -x
LENS_Y_DIMS = (1, 6)       # centroid y, flips sign under y -> -y
LENS_ANGLE_DIMS = (3, 8)   # pi-periodic position angles (uniform prior over one period)


def lens_structure_dims(param_dim: int):
    """(x_dims, y_dims, angle_dims) for a phi vector of the given length.

    12 is the full vector; 5 is lens mass alone, which is what the operator infers when the
    deflector contributes no light (see ImageSIE.lens_light). Everything that needs to know
    which coordinates are centroids or angles -- the CNN head, the flip augmentation, the
    sampler's angle wrap -- reads them from here rather than assuming 12.
    """
    if param_dim == 12:
        return LENS_X_DIMS, LENS_Y_DIMS, LENS_ANGLE_DIMS
    if param_dim == 5:
        return (0,), (1,), (3,)
    raise ValueError(f'No known lens phi layout of length {param_dim}.')



def build_image_sie_prior_specs(dataset_config: DictConfig, lens_light: bool = True) -> list:
    """Prior specs for PRISM (image-SIE): lens_mass (5), then lens_light (7) if present.

    Order matches the phi vector packed by the forward operator:
        lens_mass  = [x0, y0, q, phi, Rein]
        lens_light = [x0, y0, q, phi, n, Re, Ie]

    Ie is physically non-negative and spans several orders of magnitude, so it
    is given a truncated log-Gaussian prior (fit to the training set) when the
    config supplies lens_light.Ie; otherwise it falls back to a wide positive
    uniform prior [0, IE_PRIOR_MAX]. Ie itself stays in linear space in phi.
    """
    m = dataset_config.lens.params.mass
    mass = [_spec(m.x0), _spec(m.y0), _spec(m.q), _spec(m.phi, "phi"), _spec(m.Rein)]
    if not lens_light:
        # No deflector light means no lens-light parameters to infer: the likelihood would be
        # exactly flat in all seven of them.
        return mass
    l = dataset_config.lens.params.light
    ie_spec = _spec(l.Ie) if hasattr(l, "Ie") else {"type": "uniform", "min": 0.0, "max": IE_PRIOR_MAX}
    return mass + [
        _spec(l.x0), _spec(l.y0), _spec(l.q), _spec(l.phi, "phi"), _spec(l.n),
        _spec(l.Re), ie_spec,
    ]


def prior_center(specs: list) -> torch.Tensor:
    """Per-dimension center: gaussian/truncated mean, uniform midpoint, flat 0."""
    center = torch.zeros(len(specs))
    for i, spec in enumerate(specs):
        t = spec["type"]
        if t in ("gaussian", "truncated_gaussian"):
            center[i] = float(spec["mean"])
        elif t in ("log_gaussian", "truncated_log_gaussian"):
            center[i] = float(np.exp(spec["log_mean"]))
        elif t == "uniform":
            center[i] = 0.5 * (float(spec["min"]) + float(spec["max"]))
        else:
            center[i] = 0.0
    return center


def prior_scale(specs: list) -> torch.Tensor:
    """Per-dimension spread for initialization: gaussian std, uniform half-range, flat 1."""
    scale = torch.ones(len(specs))
    for i, spec in enumerate(specs):
        t = spec["type"]
        if t in ("gaussian", "truncated_gaussian"):
            scale[i] = max(float(spec["std"]), 1e-9)
        elif t in ("log_gaussian", "truncated_log_gaussian"):
            scale[i] = max(float(np.exp(spec["log_mean"]) * spec["log_std"]), 1e-9)
        elif t == "uniform":
            scale[i] = 0.5 * (float(spec["max"]) - float(spec["min"]))
        else:
            scale[i] = 1.0
    return scale


def prior_grad_logp(phi: torch.Tensor, specs: list) -> torch.Tensor:
    """Score of the log-prior, grad_phi log p(phi).

    Gaussian and truncated_gaussian both contribute -(x - mean) / std^2 (the
    truncation normalizer is independent of x, so it drops out of the gradient).
    Uniform and flat contribute 0.
    """
    grad = torch.zeros_like(phi)
    for i, spec in enumerate(specs):
        t = spec["type"]
        if t in ("gaussian", "truncated_gaussian"):
            std = float(spec["std"])
            if std > 0:
                grad[:, i] = -(phi[:, i] - float(spec["mean"])) / (std ** 2)
        elif t in ("log_gaussian", "truncated_log_gaussian"):
            s = float(spec["log_std"])
            if s > 0:
                lo = float(spec.get("min", 0.0))
                xmin = lo if (np.isfinite(lo) and lo > 0) else 1e-6
                x = phi[:, i].clamp_min(xmin)
                grad[:, i] = -(1.0 / x) * (1.0 + (torch.log(x) - float(spec["log_mean"])) / (s ** 2))
    return grad


def prior_reflect(phi: torch.Tensor, specs: list) -> torch.Tensor:
    """Enforce bounds by reflection (x<a -> 2a-x, x>b -> 2b-x) for bounded specs.

    Reflection keeps Langevin unbiased in the interior instead of piling mass on
    the edges. No-op for gaussian/flat.
    """
    phi = phi.clone()
    for i, spec in enumerate(specs):
        if spec["type"] not in ("truncated_gaussian", "uniform", "truncated_log_gaussian"):
            continue
        lo, hi = float(spec["min"]), float(spec["max"])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            continue
        x = phi[:, i]
        span = hi - lo
        # Fold repeatedly into [lo, hi] via triangle-wave reflection.
        y = torch.remainder(x - lo, 2 * span)
        y = torch.where(y > span, 2 * span - y, y)
        phi[:, i] = y + lo
    return phi


def prior_posterior_sample(z: torch.Tensor, specs: list, rho: float) -> torch.Tensor:
    """Split-Gibbs prior step: sample phi ~ p(phi) * N(z; phi, rho^2).

    Closed form per dimension:
        - gaussian / truncated_gaussian: Gaussian conjugate update with the prior
          N(mean, std^2), then reflect (truncated only).
        - log_gaussian / truncated_log_gaussian: conjugate update in log space
          (prior N(log_mean, log_std^2) with the coupling taken in log space),
          then exponentiate back to linear and reflect (truncated only).
        - uniform: N(z, rho^2) truncated to [min, max] via reflection.
        - flat: N(z, rho^2).
    """
    out = torch.empty_like(z)
    rho2 = float(rho) ** 2
    for i, spec in enumerate(specs):
        t = spec["type"]
        zi = z[:, i]
        if t in ("gaussian", "truncated_gaussian"):
            std = max(float(spec["std"]), 1e-9)
            v_post = 1.0 / (1.0 / std ** 2 + 1.0 / rho2)
            m_post = v_post * (float(spec["mean"]) / std ** 2 + zi / rho2)
            out[:, i] = m_post + v_post ** 0.5 * torch.randn_like(zi)
        elif t in ("log_gaussian", "truncated_log_gaussian"):
            s = max(float(spec["log_std"]), 1e-9)
            u = torch.log(zi.clamp_min(1e-12))
            v_post = 1.0 / (1.0 / s ** 2 + 1.0 / rho2)
            m_post = v_post * (float(spec["log_mean"]) / s ** 2 + u / rho2)
            out[:, i] = torch.exp(m_post + v_post ** 0.5 * torch.randn_like(zi))
        else:
            out[:, i] = zi + rho * torch.randn_like(zi)
    return prior_reflect(out, specs)


def prior_clamp(phi: torch.Tensor, specs: list) -> torch.Tensor:
    """Hard clamp to bounds; safety net to keep the simulator physically valid."""
    phi = phi.clone()
    for i, spec in enumerate(specs):
        if spec["type"] not in ("truncated_gaussian", "uniform", "truncated_log_gaussian"):
            continue
        lo, hi = float(spec["min"]), float(spec["max"])
        if np.isfinite(lo) or np.isfinite(hi):
            phi[:, i] = phi[:, i].clamp(
                min=lo if np.isfinite(lo) else None,
                max=hi if np.isfinite(hi) else None,
            )
    return phi


# ---------------------------------------------------------------------------
# Whitened parameter space.
#
# The 12 image-SIE parameters differ in scale by more than two orders of
# magnitude (lens centroid std 0.01 arcsec vs. a position angle spanning pi),
# and Ie additionally spans several decades. A single scalar learning rate,
# gradient clip and split-Gibbs rho therefore cannot suit all of them at once:
# in physical units the Ie gradient alone accounts for ~99% of the norm, so a
# joint clip starves every other parameter, and rho = 0.1 pins the lens
# centroid to its prior.
#
# Mapping each parameter to u = (phi - offset) / scale -- in log space where the
# prior is log-normal -- turns every Gaussian-family prior into a standard
# normal and every uniform prior into U[-1, 1]. One lr, one clip and one rho
# then mean the same thing in all dimensions, and rho is measured in prior
# standard deviations.
# ---------------------------------------------------------------------------

_GAUSSIAN_TYPES = ("gaussian", "truncated_gaussian")
_LOG_TYPES = ("log_gaussian", "truncated_log_gaussian")
_BOUNDED_TYPES = ("truncated_gaussian", "uniform", "truncated_log_gaussian")


def _whitening(spec: dict):
    """(offset, scale, log_space) defining u = (t(phi) - offset) / scale."""
    t = spec["type"]
    if t in _GAUSSIAN_TYPES:
        return float(spec["mean"]), max(float(spec["std"]), 1e-9), False
    if t in _LOG_TYPES:
        return float(spec["log_mean"]), max(float(spec["log_std"]), 1e-9), True
    if t == "uniform":
        lo, hi = float(spec["min"]), float(spec["max"])
        return 0.5 * (lo + hi), max(0.5 * (hi - lo), 1e-9), False
    return 0.0, 1.0, False


def prior_whiten(phi: torch.Tensor, specs: list) -> torch.Tensor:
    """Physical parameters -> whitened coordinates."""
    u = torch.empty_like(phi)
    for i, spec in enumerate(specs):
        offset, scale, log_space = _whitening(spec)
        x = torch.log(phi[:, i].clamp_min(1e-12)) if log_space else phi[:, i]
        u[:, i] = (x - offset) / scale
    return u


def prior_unwhiten(u: torch.Tensor, specs: list) -> torch.Tensor:
    """Whitened coordinates -> physical parameters."""
    phi = torch.empty_like(u)
    for i, spec in enumerate(specs):
        offset, scale, log_space = _whitening(spec)
        x = u[:, i] * scale + offset
        phi[:, i] = torch.exp(x) if log_space else x
    return phi


def prior_unwhiten_jacobian(u: torch.Tensor, specs: list) -> torch.Tensor:
    """d(phi)/d(u), used to pull a gradient w.r.t. phi into whitened space."""
    jac = torch.empty_like(u)
    for i, spec in enumerate(specs):
        offset, scale, log_space = _whitening(spec)
        if log_space:
            jac[:, i] = scale * torch.exp(u[:, i] * scale + offset)
        else:
            jac[:, i] = scale
    return jac


def prior_bounds_whitened(specs: list, device=None, dtype=None):
    """Per-dimension (lo, hi) in whitened space; +-inf where unbounded."""
    lo = torch.full((len(specs),), -float("inf"))
    hi = torch.full((len(specs),), float("inf"))
    for i, spec in enumerate(specs):
        if spec["type"] not in _BOUNDED_TYPES:
            continue
        offset, scale, log_space = _whitening(spec)
        a = float(spec["log_min"]) if log_space else float(spec["min"])
        b = float(spec["log_max"]) if log_space else float(spec["max"])
        lo[i], hi[i] = (a - offset) / scale, (b - offset) / scale
    return lo.to(device=device, dtype=dtype), hi.to(device=device, dtype=dtype)


def prior_reflect_whitened(u: torch.Tensor, specs: list) -> torch.Tensor:
    """Enforce bounds in whitened space: periodic dimensions (position angles) wrap
    around their period, every other bounded dimension reflects off its bounds.

    The ends of a periodic range are the same point (phi = 0 and phi = pi are the same
    lens), so a wall there would cut a posterior mode on the boundary into two halves
    at opposite ends of the range, between which a chain cannot cross; wrapping keeps
    the mode in one piece.
    """
    lo, hi = prior_bounds_whitened(specs, u.device, u.dtype)
    finite = torch.isfinite(lo) & torch.isfinite(hi) & (hi > lo)
    if not bool(finite.any()):
        return u
    # Substitute dummy bounds where there is nothing to reflect, so the shared
    # arithmetic below never sees an infinite span.
    lo_s = torch.where(finite, lo, torch.zeros_like(lo))
    hi_s = torch.where(finite, hi, torch.ones_like(hi))
    span = hi_s - lo_s
    y = torch.remainder(u - lo_s, 2 * span)
    reflected = torch.where(y > span, 2 * span - y, y) + lo_s
    wrapped = torch.remainder(u - lo_s, span) + lo_s
    periodic = torch.tensor([bool(spec.get("periodic", False)) for spec in specs], device=u.device)
    y = torch.where((periodic & finite).unsqueeze(0), wrapped, reflected)
    return torch.where(finite.unsqueeze(0), y, u)


def prior_clamp_whitened(u: torch.Tensor, specs: list) -> torch.Tensor:
    """Hard clamp to the whitened bounds; safety net after reflection."""
    lo, hi = prior_bounds_whitened(specs, u.device, u.dtype)
    return torch.clamp(u, min=lo, max=hi)


def prior_posterior_sample_whitened(z: torch.Tensor, specs: list, rho: float) -> torch.Tensor:
    """Split-Gibbs prior step in whitened space: u ~ p(u) * N(z; u, rho^2).

    Whitening makes every Gaussian-family prior a standard normal, so the
    conjugate update reduces to the same expression in every dimension; uniform
    and flat priors keep the plain N(z, rho^2) draw. rho is in prior standard
    deviations, so one schedule is appropriate for all parameters.
    """
    rho2 = float(rho) ** 2
    v_post = 1.0 / (1.0 + 1.0 / rho2)
    m_post = v_post * z / rho2
    conjugate = torch.tensor(
        [spec["type"] in _GAUSSIAN_TYPES + _LOG_TYPES for spec in specs], device=z.device
    ).unsqueeze(0)
    out = torch.where(
        conjugate,
        m_post + v_post ** 0.5 * torch.randn_like(z),
        z + rho * torch.randn_like(z),
    )
    return prior_reflect_whitened(out, specs)


def prior_grad_logp_whitened(u: torch.Tensor, specs: list) -> torch.Tensor:
    """Score of the prior in whitened space, grad_u log p(u).

    Whitening maps every Gaussian-family prior (log-space ones included) to a standard
    normal, so the score is -u there; uniform and flat priors are constant in the
    interior and contribute 0, their bounds being enforced by reflection instead.
    """
    conjugate = torch.tensor(
        [spec["type"] in _GAUSSIAN_TYPES + _LOG_TYPES for spec in specs], device=u.device
    ).unsqueeze(0)
    return torch.where(conjugate, -u, torch.zeros_like(u))


def prior_wrap_angles_whitened(u: torch.Tensor, specs: list, angle_dims=LENS_ANGLE_DIMS) -> torch.Tensor:
    """Wrap periodic dimensions back into their whitened range instead of reflecting.

    A position angle is pi-periodic, so its whitening (uniform prior over one
    period) maps it onto [-1, 1] with period exactly 2 -- u = 1 and u = -1 are the
    same lens. prior_reflect_whitened wraps them too when their spec is marked
    periodic (as _spec does for phi); this is for an explicit list of angle dims.
    """
    u = u.clone()
    for i in angle_dims:
        if specs[i]["type"] != "uniform":
            continue
        u[:, i] = torch.remainder(u[:, i] + 1.0, 2.0) - 1.0
    return u
