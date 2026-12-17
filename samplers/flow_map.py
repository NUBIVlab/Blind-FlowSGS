"""
    Prior step of the split-Gibbs samplers (FlowSGS, BlindFlowSGS) with optional flow maps.

    The prior step draws `x ~ p(x | z) \propto exp[-g(x) - ||x - z||^2 / (2 rho^2)]`. By default it
    integrates the reverse interpolant ODE/SDE from `t_from_rho(rho)`; a Meta Flow Map can replace
    that integration with one network evaluation, either for the whole run
    (`prior_step`) or only while rho anneals (`accelerate`).
"""

import numpy as np
import torch


FLOW_MAP_KINDS = ('mfm',)
EXPECTED_MODEL = {'mfm': 'linear-mfm_ncsnpp_64'}


def check_flow_map(model, kind, role):
    """Raise unless `model` is the flow map that `kind` ('mfm') needs.

        A Meta Flow Map is recognised by its context conditioner `map_cond` and declares
        `FLOW_INIT_MODULES`, which a plain velocity network does not.
    """
    if not hasattr(type(model), 'FLOW_INIT_MODULES'):
        raise TypeError(
            f"{role}='{kind}' needs a flow map (e.g. model={EXPECTED_MODEL[kind]}), got "
            f'{type(model).__name__}, which predicts an instantaneous velocity rather than a flow map.'
        )
    if not hasattr(model, 'map_cond'):
        raise TypeError(
            f"{role}='{kind}' expects a conditional Meta Flow Map, but {type(model).__name__} "
            f'is deterministic. Use model={EXPECTED_MODEL[kind]}.'
        )


def mfm_prior_step(model, interpolant, x_start, rho, num_steps=1):
    """Draw the prior variable with a Meta Flow Map.

        The flow prior step integrates the reverse ODE/SDE from the noise level rho down to the
        data end. An MFM compresses that whole trajectory: `X_{s,u}(.; t, x_t)` maps exogenous
        noise straight to a draw from the conditional posterior `p(x_1 | x_t)`.

        The outer context reproduces what `StochasticInterpolantSampler` would have started
        from: the time `t_rho` at which the interpolant's noise-to-signal ratio equals rho, and
        `x_start` scaled into the interpolant's coordinates at that time. The map itself runs the
        full span, from the noise end `s = 1 - eps` to the data end `u = eps`, in `num_steps`
        evaluations of the residual form `X_{s,u}(x) = x + (u - s) * v`.
    """
    eps = interpolant.epsilon_t
    t_rho = float(np.clip(interpolant.t_from_rho(rho), eps, 1.0 - eps))
    x_cond = x_start * interpolant.alpha(t_rho)         # conditioning state at t_rho
    x = torch.randn_like(x_start)                       # exogenous noise, x_0 ~ p_0
    ts = np.linspace(1.0 - eps, eps, num_steps + 1)     # noise end -> data end
    for s_map, u_map in zip(ts[:-1], ts[1:]):
        x = x + (u_map - s_map) * model(x, float(s_map), float(u_map), t_rho, x_cond)
    return x


class FlowMapPrior:
    """The prior step, dispatched over `prior_step` and `accelerate`.

        Parameters:
            model (torch.nn.Module): the prior network -- a velocity model for
                `prior_step='flow'`, otherwise the matching flow map.
            interpolant: interpolant defining `t_from_rho` and `alpha`.
            reverse_sampler (StochasticInterpolantSampler): integrator for the flow prior step.
            prior_step (str): 'flow' (reverse ODE/SDE integration) or 'mfm' (one flow-map
                evaluation for every step).
            accelerate (str): null or 'mfm'. Stands `acc_model` in for the flow prior
                while rho is still above `rho_floor`; the flow prior resumes at `rho_floor`.
                Needs `prior_step='flow'`.
            acc_model (torch.nn.Module): the flow map used by `accelerate`.
            acc_steps (int): evaluations the map takes per prior step (accelerate only).
            rho_floor (float): final value of the rho schedule.
            sde, correct_timestep (bool): passed to the flow prior step.
    """

    def __init__(self, model, interpolant, reverse_sampler, prior_step='flow', accelerate=None,
                 acc_model=None, acc_steps=1, rho_floor=0.0, sde=True, correct_timestep=True):
        self.model = model
        self.interpolant = interpolant
        self.reverse_sampler = reverse_sampler
        self.sde = sde
        self.correct_timestep = correct_timestep

        self.prior_step = prior_step.lower()
        if self.prior_step not in ('flow',) + FLOW_MAP_KINDS:
            raise NotImplementedError(f'Unsupported prior step: {prior_step}.')
        if self.prior_step in FLOW_MAP_KINDS:
            check_flow_map(model, self.prior_step, 'prior_step')

        self.accelerate = None if accelerate is None else accelerate.lower()
        self.acc_model = None
        if self.accelerate is not None:
            if self.accelerate not in FLOW_MAP_KINDS:
                raise ValueError(f"accelerate must be null or 'mfm', got {accelerate!r}.")
            if self.prior_step != 'flow':
                raise ValueError(
                    f"accelerate='{self.accelerate}' needs prior_step='flow' (it accelerates the "
                    f"flow prior), got prior_step='{self.prior_step}'."
                )
            if acc_model is None:
                raise ValueError(
                    f"accelerate='{self.accelerate}' needs `acc_model`; set `acc_model` in "
                    'sample.yaml (model@acc_model=...) to the flow-map config to use while rho anneals.'
                )
            check_flow_map(acc_model, self.accelerate, 'accelerate')
            if int(acc_steps) < 1:
                raise ValueError(f'acc_steps must be >= 1, got {acc_steps}.')
            self.acc_model = acc_model.eval().requires_grad_(False)
        self.acc_steps = int(acc_steps)
        self.rho_floor = float(rho_floor)

    @torch.no_grad()
    def __call__(self, x_start, rho):
        if self.accelerate is not None and rho > self.rho_floor * (1.0 + 1e-9):
            # Still annealing: the map stands in for the integration.
            return mfm_prior_step(self.acc_model, self.interpolant, x_start, rho, num_steps=self.acc_steps)
        if self.prior_step == 'mfm':
            return mfm_prior_step(self.model, self.interpolant, x_start, rho)
        return self.reverse_sampler.sample(self.model, x_start, SDE=self.sde, rho=rho,
                                           correct_timestep=self.correct_timestep, verbose=False)
