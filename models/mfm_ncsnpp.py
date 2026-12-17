"""
    NCSNpp adapted into a Meta Flow Map (MFM) network from the paper "Meta Flow Maps Enable Scalable Reward Alignment".
    Adapted from https://github.com/devzhk/InverseBench/blob/main/models/ncsnpp_new.py.
    Official implementation: https://github.com/adh1s/mfm.
"""

import numpy as np
import torch
from torch.nn.functional import silu

from interpolants import get_interpolant
from models.modules import *
from models.ncsnpp import NCSNpp


class MFMNCSNpp(NCSNpp):
    """NCSNpp conditioned on (s, u, t, x_t), predicting the average velocity v_{s,u}(x_s; t, x_t).

        The additions are zero-initialized, so at initialization this network reproduces the
        underlying flow model exactly for every (u, t, x_t) -- which is what lets an MFM be
        warm-started from a pretrained flow checkpoint. Times enter through `sigma(.)` rather than raw, so the pretrained `map_noise`
        weights keep the meaning they were trained with.

        Parameters:
            schedule (str): interpolant schedule, used to turn times into the network's
                `sigma` conditioning and to build the `alpha(t)` gate.
            zero_init (bool): zero-initialize the (u, t) time conditioners so the network is
                identical to the base flow model at init. Keep True to warm-start from a flow
                checkpoint; set False when training from scratch. `map_cond` is always
                zero-initialized, since that is what makes x_t enter gradually.
            Remaining parameters are those of `NCSNpp`.
    """

    # Modules an MFM adds on top of a plain flow network.
    FLOW_INIT_MODULES = ('map_u', 'map_t', 'map_cond')

    def __init__(self, img_resolution, in_channels, out_channels, model_channels=128,
                 channel_mult_noise=1, schedule='linear', zero_init=True, **kwargs):
        super().__init__(img_resolution=img_resolution, in_channels=in_channels,
                         out_channels=out_channels, model_channels=model_channels,
                         channel_mult_noise=channel_mult_noise, **kwargs)
        self.interpolant = get_interpolant(schedule)
        noise_channels = model_channels * channel_mult_noise
        init_zero = dict(init_mode='xavier_uniform', init_weight=0, init_bias=0)
        # The time conditioners are zero-init only when warm-starting, so that the network begins as an exact copy of the pretrained flow model. 
        init_time = init_zero if zero_init else dict(init_mode='xavier_uniform')

        self.map_u = Linear(in_features=noise_channels, out_features=noise_channels, **init_time)
        self.map_t = Linear(in_features=noise_channels, out_features=noise_channels, **init_time)
        self.map_cond = Conv2d(in_channels=in_channels, out_channels=model_channels, kernel=3, **init_zero)

    @staticmethod
    def _as_batch(v, x):
        """Broadcast a scalar / 0-D / length-1 time to a batch-length 1-D tensor."""
        v = torch.as_tensor(v, device=x.device, dtype=x.dtype)
        if v.ndim == 0:
            v = v.reshape(1)
        if v.shape[0] == 1 and x.shape[0] > 1:
            v = v.expand(x.shape[0])
        return v

    def _embed_time(self, v):
        """The base model's time embedding, including its sin/cos swap."""
        emb = self.map_noise(v)
        return emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)

    def forward(self, x_s, s, u, t, x_t, class_labels=None, augment_labels=None):
        x = x_s
        s, u, t = (self._as_batch(v, x) for v in (s, u, t))

        # Mapping. The s-embedding reuses the pretrained path; u and t are zero-init additions.
        emb = self._embed_time(self.interpolant.sigma(s))
        emb = emb + self.map_u(self._embed_time(self.interpolant.sigma(u)))
        emb = emb + self.map_t(self._embed_time(self.interpolant.sigma(t)))
        if self.map_label is not None:
            tmp = class_labels
            if self.training and self.label_dropout:
                tmp = tmp * (torch.rand([x.shape[0], 1], device=x.device) >= self.label_dropout).to(tmp.dtype)
            emb = emb + self.map_label(tmp * np.sqrt(self.map_label.in_features))
        if self.map_augment is not None and augment_labels is not None:
            emb = emb + self.map_augment(augment_labels)
        emb = silu(self.map_layer0(emb))
        emb = silu(self.map_layer1(emb))

        # Spatial context, gated by alpha(t).
        side = self.interpolant.alpha(t).view(-1, 1, 1, 1) * self.map_cond(x_t)

        # Encoder.
        skips = []
        aux = x
        for name, block in self.enc.items():
            if 'aux_down' in name:
                aux = block(aux)
            elif 'aux_skip' in name:
                x = skips[-1] = x + block(aux)
            elif 'aux_residual' in name:
                x = skips[-1] = aux = (x + block(aux)) / np.sqrt(2)
            else:
                x = block(x, emb) if isinstance(block, UNetBlock) else block(x)
                if side is not None:        # inject once, straight after the stem convolution
                    x = x + side
                    side = None
                skips.append(x)

        # Decoder.
        aux = None
        tmp = None
        for name, block in self.dec.items():
            if 'aux_up' in name:
                aux = block(aux)
            elif 'aux_norm' in name:
                tmp = block(x)
            elif 'aux_conv' in name:
                tmp = block(silu(tmp))
                aux = tmp if aux is None else tmp + aux
            else:
                if x.shape[1] != block.in_channels:
                    x = torch.cat([x, skips.pop()], dim=1)
                x = block(x, emb)
        return aux
