"""Offline-trained pixel predictor for Truepix: features, model, loss.

Everything a C++ port needs is defined here: the padded canvas (exactly Truepix's Canvas rules),
the window offsets, the normalisation and the MLP.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 4


def pad_canvas(img):
    """img: uint8 tensor (C, H, W) -> float tensor (C, H+8, W+8) laid out like Truepix's Canvas.

    Rows above the image and column -4 are 0 (Canvas buffers start at 0). Columns -3..-1 of row y
    hold the row above's first pixel (128 on row 0). Columns W..W+2 hold the row's last pixel,
    column W+3 is 0. Rows H and H+1 copy row H-1 (including its padding); rows H+2, H+3 are 0.
    """
    C, H, W = img.shape
    P = torch.zeros((C, H + 2 * PAD, W + 2 * PAD), dtype=torch.float32, device=img.device)
    f = img.float()
    P[:, PAD:PAD + H, PAD:PAD + W] = f
    left = torch.empty((C, H), device=img.device)
    left[:, 0] = 128.0
    left[:, 1:] = f[:, :-1, 0]
    P[:, PAD:PAD + H, 1:PAD] = left[:, :, None]
    P[:, PAD:PAD + H, PAD + W:PAD + W + 3] = f[:, :, W - 1:W]
    P[:, PAD + H] = P[:, PAD + H - 1]
    P[:, PAD + H + 1] = P[:, PAD + H - 1]
    return P


def cur_offsets(R, C):
    """Causal window of the plane being coded: rows y-R..y-1 at dx -C..C, then row y at dx -C..-1."""
    offs = [(dx, dy) for dy in range(-R, 0) for dx in range(-C, C + 1)]
    offs += [(dx, 0) for dx in range(-C, 0)]
    return offs


def prev_offsets(R, C):
    """Window of an earlier plane: rows y-R..y+2 at dx -C..+2 (Truepix's LOOK=2 allows up to (x+2, y+2))."""
    return [(dx, dy) for dy in range(-R, 3) for dx in range(-C, 3)]


class Config:
    def __init__(self, R=3, C=3, PR=2, PC=2, hidden=(256, 256, 256), K=5, norm="act"):
        self.R, self.C, self.PR, self.PC, self.hidden, self.K, self.norm = R, C, PR, PC, tuple(hidden), K, norm

    def dict(self):
        return dict(R=self.R, C=self.C, PR=self.PR, PC=self.PC, hidden=list(self.hidden), K=self.K, norm=self.norm)


def n_inputs(cfg, nprev):
    return len(cur_offsets(cfg.R, cfg.C)) + nprev * (len(prev_offsets(cfg.PR, cfg.PC)) + 1) + 2


_OFFS = {}


def _offs(kind, R, C, device):
    key = (kind, R, C, str(device))
    if key not in _OFFS:
        o = cur_offsets(R, C) if kind == "cur" else prev_offsets(R, C)
        _OFFS[key] = (torch.tensor([dx for dx, dy in o], device=device), torch.tensor([dy for dx, dy in o], device=device))
    return _OFFS[key]


def features(P, plane, prev, xs, ys, cfg):
    """P: padded canvas (C, Hp, Wp). plane: channel index being coded. prev: earlier channel indices.
    xs, ys: long tensors of image coordinates. Returns (feat (N, D), centre c, scale s, true value).
    """
    Wp = P.shape[2]
    base = (ys + PAD) * Wp + (xs + PAD)
    return features_flat(P.reshape(P.shape[0], -1), plane, prev, base, Wp, cfg)


def features_flat(F2, plane, prev, base, Wp, cfg):
    """F2: (C, L) buffer of padded canvases laid end to end; base: flat index of (x, y) for each sample;
    Wp: padded row length (int, or a tensor with one value per sample).

    c = (W + N) / 2.  s = 32 for norm 'fixed'; for norm 'act'
    s = 2 + (|W-NW| + |N-NW| + |N-NE| + |W-WW| + |N-NN|) / 5   (all of the coded plane).
    Features, in order:
      (v - c) / s for each cur_offsets(R, C) of the coded plane,
      for each earlier plane q (in coding order): (q(x',y') - q(x,y)) / s for each prev_offsets(PR, PC),
          then (q(x,y) - c) / s,
      then c / 128 - 1, then log(s) - 2.
    Feature values are clamped to [-8, 8].
    """
    Pp = F2[plane]
    Wcol = Wp[:, None] if torch.is_tensor(Wp) else Wp

    def g(flat, dx, dy):
        return flat[base + dy * (Wp if not torch.is_tensor(Wp) else Wp) + dx].float()

    Wv, Nv, NWv, NEv = g(Pp, -1, 0), g(Pp, 0, -1), g(Pp, -1, -1), g(Pp, 1, -1)
    WWv, NNv = g(Pp, -2, 0), g(Pp, 0, -2)
    c = 0.5 * (Wv + Nv)
    if cfg.norm == "fixed":
        s = torch.full_like(c, 32.0)
    else:
        s = 2.0 + ((Wv - NWv).abs() + (Nv - NWv).abs() + (Nv - NEv).abs() + (Wv - WWv).abs() + (Nv - NNv).abs()) / 5.0
    inv = 1.0 / s
    cdx, cdy = _offs("cur", cfg.R, cfg.C, F2.device)
    ci = base[:, None] + cdy[None, :] * Wcol + cdx[None, :]
    cols = [(Pp[ci].float() - c[:, None]) * inv[:, None]]
    pdx, pdy = _offs("prev", cfg.PR, cfg.PC, F2.device)
    pi = base[:, None] + pdy[None, :] * Wcol + pdx[None, :]
    for q in prev:
        Pq = F2[q]
        qc = Pq[base].float()
        cols.append((Pq[pi].float() - qc[:, None]) * inv[:, None])
        cols.append(((qc - c) * inv)[:, None])
    cols.append((c / 128.0 - 1.0)[:, None])
    cols.append((torch.log(s) - 2.0)[:, None])
    feat = torch.cat(cols, 1).clamp(-8.0, 8.0)
    return feat, c, s, Pp[base].float()


class Net(nn.Module):
    def __init__(self, din, cfg):
        super().__init__()
        layers, d = [], din
        for h in cfg.hidden:
            layers.append(nn.Linear(d, h))
            d = h
        self.layers = nn.ModuleList(layers)
        self.out = nn.Linear(d, 3 * cfg.K)
        self.K = cfg.K
        with torch.no_grad():
            self.out.weight.mul_(0.1)
            self.out.bias.zero_()

    def forward(self, x):
        for l in self.layers:
            x = F.leaky_relu(l(x), 0.01)
        return self.out(x)

    def macs(self):
        return sum(l.in_features * l.out_features for l in self.layers) + self.out.in_features * self.out.out_features


def mixture_params(raw, c, s, K):
    """raw (N, 3K) -> logit weights, means mu = c + s * raw_mu, log scales log(s) + raw_ls (>= log 0.05)."""
    logit = raw[:, :K]
    mu = c[:, None] + s[:, None] * raw[:, K:2 * K]
    ls = torch.clamp(torch.log(s)[:, None] + raw[:, 2 * K:], min=math.log(0.05), max=math.log(200.0))
    return logit, mu, ls


def nll_bits(raw, c, s, v, K):
    """-log2 P(v) under the discretised logistic mixture with bins [v-0.5, v+0.5], open at 0 and 255."""
    raw = raw.float()
    logit, mu, ls = mixture_params(raw, c, s, K)
    inv = torch.exp(-ls)
    x = v[:, None] - mu
    up = (x + 0.5) * inv
    lo = (x - 0.5) * inv
    cdf_up = torch.sigmoid(up)
    cdf_lo = torch.sigmoid(lo)
    log_cdf_up = up - F.softplus(up)          # log sigmoid(up), used at v = 0
    log_1m_cdf_lo = -F.softplus(lo)           # log (1 - sigmoid(lo)), used at v = 255
    mid = x * inv
    log_pdf_mid = mid - ls - 2.0 * F.softplus(mid)
    delta = cdf_up - cdf_lo
    log_mid = torch.where(delta > 1e-5, torch.log(delta.clamp(min=1e-12)), log_pdf_mid)
    vv = v[:, None].expand_as(x)
    lp = torch.where(vv < 0.5, log_cdf_up, torch.where(vv > 254.5, log_1m_cdf_lo, log_mid))
    lp = lp + F.log_softmax(logit, 1)
    return -torch.logsumexp(lp, 1) / math.log(2.0)


PLANES = [(1, []), (0, [1]), (2, [1, 0])]  # (channel, earlier channels) in Truepix coding order G, R, B
NAMES = ["G", "R", "B"]


def build(cfg, device):
    return [Net(n_inputs(cfg, len(prev)), cfg).to(device) for _, prev in PLANES]
