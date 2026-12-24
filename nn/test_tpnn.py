"""Checks: bin masses sum to 1, and features read only what Truepix can see. python nn/test_tpnn.py"""
import os, sys

try:  # under pytest from the repo root, skip when PyTorch isn't installed; the codec's tests don't need it
    import pytest
    torch = pytest.importorskip("torch")
except ImportError:  # run directly in the nn/ environment
    import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tpnn


def test_mass():
    torch.manual_seed(0)
    K = 5
    raw = torch.randn(7, 3 * K).double() * 2
    c = torch.tensor([0., 3, 128, 250, 255, 60, 100]).double()
    s = torch.tensor([2., 5, 30, 3, 2, 0.1, 80]).double()
    tot = sum(torch.exp2(-tpnn.nll_bits(raw, c, s, torch.full((7,), float(v)).double(), K)) for v in range(256))
    assert torch.allclose(tot, torch.ones(7, dtype=torch.float64), atol=1e-6), tot


def test_causal():
    torch.manual_seed(0)
    cfg = tpnn.Config(4, 4, 4, 4, [8])
    H, W = 12, 14
    im = torch.randint(0, 256, (3, H, W), dtype=torch.uint8)
    for pl, prev in tpnn.PLANES:
        for y in range(H):
            for x in range(W):
                f0 = tpnn.features(tpnn.pad_canvas(im), pl, prev, torch.tensor([x]), torch.tensor([y]), cfg)[0]
                im2 = im.clone()
                fl = im2[pl].view(-1)
                fl[y * W + x:] = torch.randint(0, 256, (H * W - y * W - x,), dtype=torch.uint8)
                for q in prev:  # Truepix waits until the earlier plane has done (x+2, y+2)
                    fq = im2[q].view(-1)
                    st = min(H * W, (y + 2) * W + min(x + 2, W - 1) + 1)
                    fq[st:] = torch.randint(0, 256, (H * W - st,), dtype=torch.uint8)
                for q in range(3):
                    if q != pl and q not in prev:
                        im2[q] = torch.randint(0, 256, (H, W), dtype=torch.uint8)
                f1 = tpnn.features(tpnn.pad_canvas(im2), pl, prev, torch.tensor([x]), torch.tensor([y]), cfg)[0]
                assert torch.equal(f0, f1), (pl, x, y)


if __name__ == "__main__":
    test_mass(); test_causal(); print("ok")
