"""
    Loss functions for the training of diffusion models.
    Adapted from https://github.com/devzhk/InverseBench/blob/main/models/loss.py.
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from interpolants import get_interpolant


class VPLoss:
    """
        Loss function corresponding to the variance preserving (VP) formulation from the paper 
        "Score-Based Generative Modeling through Stochastic Differential Equations".
    """
    def __init__(self, beta_d=19.9, beta_min=0.1, epsilon_t=1e-5, **kwargs):
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.epsilon_t = epsilon_t

    def __call__(self, net, images, labels=None, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma(1 + rnd_uniform * (self.epsilon_t - 1))
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

    def sigma(self, t):
        t = torch.as_tensor(t)
        return ((0.5 * self.beta_d * (t ** 2) + self.beta_min * t).exp() - 1).sqrt()


class VELoss:
    """
        Loss function corresponding to the variance exploding (VE) formulation from the paper 
        "Score-Based Generative Modeling through Stochastic Differential Equations".
    """
    def __init__(self, sigma_min=0.02, sigma_max=100, **kwargs):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def __call__(self, net, images, labels=None, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma_min * ((self.sigma_max / self.sigma_min) ** rnd_uniform)
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss


class EDMLoss:
    """
        Loss function corresponding to the EDM formulation from the paper 
        "Elucidating the Design Space of Diffusion-Based Generative Models".
    """
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5, **kwargs):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, net, images, labels=None, augment_pipe=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss


class VelocityLoss:
    def __init__(self, schedule='linear', **kwargs):
        self.interpolant = get_interpolant(schedule)

    def __call__(self, net, images, labels=None, augment_pipe=None):
        t = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        t = self.interpolant.epsilon_t + t * (1.0 - self.interpolant.epsilon_t)
        alpha_t, sigma_t, dalpha_t, dsigma_t = self.interpolant.coeffs(t)
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        noise = torch.randn_like(y)

        x_t = alpha_t * y + sigma_t * noise      # interpolated sample
        v_target = dalpha_t * y + dsigma_t * noise  # = noise - y for linear

        v_pred = net(x_t, sigma_t.flatten(), labels, augment_labels=augment_labels)
        loss = ((v_pred - v_target) ** 2).mean(dim=[1, 2, 3])
        return loss


class MFMLoss:
    """Meta Flow Map (MFM) training loss, `L_MFM = L_diag + L_cons`.

        Implements the four consistency objectives of "Meta Flow Maps Enable
        Scalable Reward Alignment" (Potaptchik et al., 2026), in both supervision regimes:
        `self` (bootstrap off the model's own diagonal) and `teacher` (regress onto the
        analytical conditional drift of a pretrained flow, i.e. distillation).

        An MFM is a flow map `X_{s,u}` that is additionally conditioned on an outer context
        `(t, x_t)`, so that `X_{s,u}(.; t, x_t)` transports the prior to the conditional
        posterior `p(x_1 | x_t)`. It is parametrized in residual form:

            X_{s,u}(x; t, x_t) = x + (u - s) * v(x; s, u, t, x_t)

        Time convention follows this codebase, NOT the paper: t=0 is data and t=1 is noise,
        with `x_t = alpha(t) * x_1 + sigma(t) * x_0`. The paper's (alpha, beta, t) map to
        (sigma, alpha, 1-t) here. Maps therefore run from a noisier time `s` to a cleaner
        time `u <= s`, matching the integration direction of StochasticInterpolantSampler.

        Expected network signature:

            net(x_s, s, u, t, x_t, labels) -> v_{s,u}(x_s; t, x_t)

        where `x_s`, `x_t` are (batch_size, ...) and `s`, `u`, `t` are 1-D tensors of shape
        (batch_size,). This differs from the plain velocity nets in this file, which take
        (x, sigma, labels): an MFM needs the two map endpoints and the outer context as well.

        Parameters:
            objective (str): consistency rule, one of 'eulerian', 'lagrangian', 'mf',
                'semigroup'.
            distillation (bool): if True use the teacher-supervised variants, which regress
                onto the conditional drift `b_bar` supplied via `teacher_drift`; if False use
                self-distillation. The paper only defines teacher variants for 'eulerian' and
                'lagrangian'.
            schedule (str): interpolant schedule, as in `VelocityLoss`.
            p_diag, p_cons (float): adaptive-weighting exponents for the diagonal
                and consistency terms. 0 (the default) is the plain L2 loss; the paper uses
                (1.0, 1.0) in general and (0.5, 1.0) for its best XL/2 configuration.
            c (float): stabilizer in the adaptive weight's denominator. The paper fixes it at
                0.01 against a summed error; see `weighted_error` on why that does not
                transfer unchanged to the mean-reduced error used here.
            teacher_drift (callable): required when `distillation` is True. Called as
                `teacher_drift(x, s, t, x_t)` and must return the conditional drift
                `b_bar_s(x; t, x_t)`. Injected rather than derived here
                because the paper specifies it only up to the reparametrized time `t*` and
                the sufficient statistic `S`, which it defers to GLASS (Holderrieth et al.).
    """
    OBJECTIVES = ('eulerian', 'lagrangian', 'mf', 'semigroup')
    TEACHER_OBJECTIVES = ('eulerian', 'lagrangian')

    def __init__(self, objective='mf', distillation=False, schedule='linear',
                 teacher_drift=None, p_diag=1.0, p_cons=1.0, c=0.01, **kwargs):
        if objective not in self.OBJECTIVES:
            raise ValueError(f"Unknown MFM objective '{objective}'. Choose from {list(self.OBJECTIVES)}")
        if distillation:
            if objective not in self.TEACHER_OBJECTIVES:
                raise ValueError(
                    f"The MFM paper defines no teacher variant for '{objective}'; "
                    f"teacher supervision is available for {list(self.TEACHER_OBJECTIVES)}."
                )
            if teacher_drift is None:
                raise ValueError("distillation=True requires `teacher_drift`, the conditional drift b_bar.")
        for name, p in (('p_diag', p_diag), ('p_cons', p_cons)):
            if p < 0.0:
                raise ValueError(f'{name} must be non-negative, got {p}.')
        if c <= 0.0 and (p_diag or p_cons):
            raise ValueError('c must be positive when adaptive weighting is enabled.')
        self.objective = objective
        self.distillation = distillation
        self.teacher_drift = teacher_drift
        self.p_diag, self.p_cons, self.c = p_diag, p_cons, c
        self.interpolant = get_interpolant(schedule)

    def weighted_error(self, delta, p):
        """Adaptively weighted squared error: `sg(w) * ||d||^2`, `w = 1/(||d||^2 + c)^p`.

            `p = 0` recovers the plain L2 loss. Because the weight is detached it rescales the
            gradient without being differentiated through, so the gradient magnitude goes as
            `||d|| / (||d||^2 + c)^p`: constant at `p = 0.5` (per-sample gradient
            normalization) and decaying at `p = 1.0` (large errors actively suppressed). This
            also normalizes the diagonal and consistency terms independently, so their relative
            pull stops depending on their raw scales.

            Note the error is averaged over pixels here, where the paper sums. `c` therefore sits
            at a different point relative to a typical `||d||^2` than the paper's fixed 0.01,
            which is why it is exposed rather than hard-coded.

            Parameters:
                delta (torch.Tensor): regression error, shape (batch_size, ...).
                p (float): weighting exponent for this term.
            Returns:
                torch.Tensor: per-sample loss, shape (batch_size,).
        """
        squared_error = (delta ** 2).mean(dim=[1, 2, 3])
        if p == 0.0:
            return squared_error
        return squared_error / (squared_error.detach() + self.c) ** p

    def sample_times(self, batch_size, device, dtype=torch.float32):
        """Sample the outer context time `t` and an ordered map pair `u <= s`."""
        eps = self.interpolant.epsilon_t
        t, a, b = (eps + torch.rand([batch_size], device=device, dtype=dtype) * (1.0 - eps)
                   for _ in range(3))
        return t, torch.maximum(a, b), torch.minimum(a, b)   # t, s, u

    def __call__(self, net, images, labels=None, augment_pipe=None, return_terms=False):
        """Evaluate the loss under the one attention backend that supports forward-mode AD.

            `scaled_dot_product_attention` implements a JVP rule only for the math backend;
            the fused flash and memory-efficient kernels raise. Three of the four objectives
            differentiate through the network with `torch.func.jvp`, so the choice is load
            bearing. NCSNpp already lands on math by accident -- it hands SDPA 3-D q/k/v,
            which the fused kernels reject -- and pinning it costs ~2% of a single attention
            block, so make the requirement explicit rather than incidental.
        """
        with sdpa_kernel(SDPBackend.MATH):
            return self._compute(net, images, labels, augment_pipe, return_terms)

    def _compute(self, net, images, labels=None, augment_pipe=None, return_terms=False):
        x_1, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        t, s, u = self.sample_times(x_1.shape[0], x_1.device, x_1.dtype)
        t4, s4, u4 = (v.view(-1, 1, 1, 1) for v in (t, s, u))

        # Coupled interpolants: the outer context and the inner state share the data
        # point x_1 but use independent prior draws.
        x_0, x_0_bar = torch.randn_like(x_1), torch.randn_like(x_1)
        a_t, s_t, _, _ = self.interpolant.coeffs(t4)
        a_s, s_s, da_s, ds_s = self.interpolant.coeffs(s4)
        x_t = a_t * x_1 + s_t * x_0                 # outer conditioning state
        x_s = a_s * x_1 + s_s * x_0_bar             # inner state the map acts on
        dx_s = da_s * x_1 + ds_s * x_0_bar          # d/ds of the auxiliary path

        def v(x, s_in, u_in):
            return net(x, s_in, u_in, t, x_t, labels)

        # 1. Diagonal loss: anchor the instantaneous field v_{s,s} to the conditional drift.
        #    Self-distillation regresses onto the interpolant derivative, distillation onto the
        #    teacher drift.
        v_diag = v(x_s, s, s)
        diag_target = self.teacher_drift(x_s, s, t, x_t) if self.distillation else dx_s
        loss_diag = self.weighted_error(v_diag - diag_target.detach(), self.p_diag)

        # 2. Consistency loss.
        if self.objective == 'semigroup':
            # X_{s,u} == X_{w,u} . X_{s,w}  for w between the endpoints.
            w4 = u4 + torch.rand_like(u4) * (s4 - u4)
            w = w4.flatten()
            x_su = x_s + (u4 - s4) * v(x_s, s, u)
            with torch.no_grad():
                x_sw = x_s + (w4 - s4) * v(x_s, s, w)
                x_wu = x_sw + (u4 - w4) * v(x_sw, w, u)
            loss_cons = self.weighted_error(x_su - x_wu.detach(), self.p_cons)

        elif self.objective == 'lagrangian':
            # v_{s,u} == v_{u,u}(X_{s,u}) - (u-s) d_u v_{s,u}
            v_su, dv_du = torch.func.jvp(lambda u_in: v(x_s, s, u_in), (u,), (torch.ones_like(u),))
            with torch.no_grad():
                x_su = x_s + (u4 - s4) * v_su
                v_end = self.teacher_drift(x_su, u, t, x_t) if self.distillation else v(x_su, u, u)
            target = v_end - (u4 - s4) * dv_du
            loss_cons = self.weighted_error(v_su - target.detach(), self.p_cons)

        else:
            # Eulerian / Mean Flow: v_{s,u} == (u-s) d_s v_{s,u} + v_inst . grad X_{s,u}.
            # Substituting X = x + (u-s) v collapses the right-hand side to
            #   v_inst + (u-s) * [d_s v + v_inst . grad v],
            # whose bracket is the JVP of v along (ds=1, dx=v_inst).
            if self.objective == 'mf':
                v_inst = dx_s                                   # interpolant velocity
            elif self.distillation:
                v_inst = diag_target        # same call as the diagonal's; reuse, don't repeat
            else:
                v_inst = v_diag                                 # model's own diagonal
            v_inst = v_inst.detach()
            v_su, dv = torch.func.jvp(
                lambda s_in, x_in: v(x_in, s_in, u), (s, x_s), (torch.ones_like(s), v_inst)
            )
            target = v_inst + (u4 - s4) * dv
            loss_cons = self.weighted_error(v_su - target.detach(), self.p_cons)

        return (loss_diag, loss_cons) if return_terms else loss_diag + loss_cons


class LossWrapper(torch.nn.Module):
    """Pairs a network with its loss so that the whole computation lives inside one module.

        DDP must wrap *this*, not the network. DDP's `forward` mutates captured tensors in
        place (`aten::copy_`), which `torch.func` transforms forbid, so any loss that takes a
        JVP -- `MFMLoss` with the eulerian / lagrangian / mf objectives -- raises if
        the transform is applied around a DDP-wrapped network. Wrapping the loss instead
        keeps DDP's in-place work outside the transform, while its reducer still arms on the
        returned loss, so gradients are all-reduced exactly as usual.

        It also keeps DDP to one forward per backward. A loss that evaluates the network
        several times per step (again, `MFMLoss`) would otherwise drive several DDP forwards
        into a single backward, which the reducer does not expect.

        Usage:
            loss_fn = DDP(LossWrapper(model, loss_fn), device_ids=[local_rank])
            loss = loss_fn(x).mean()

        `model` stays the unwrapped network, so EMA updates, gradient clipping, and
        checkpointing continue to reference it directly.
    """

    def __init__(self, model, loss_fn):
        super().__init__()
        self.model = model
        self.loss_fn = loss_fn

    def forward(self, images, *args, **kwargs):
        return self.loss_fn(self.model, images, *args, **kwargs)
