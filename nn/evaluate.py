"""Standalone code length of the predictors on the dev crops (bits per sample).

  python nn/evaluate.py nn/runs/<name>/model.pt
"""
import glob, json, os, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tpnn

BENCH = os.environ.get("TRUEPIX_BENCH", os.path.join(os.path.expanduser("~"), "truepix-bench"))
DEV = os.path.join(BENCH, "images", "dev")


@torch.no_grad()
def plane_bits(net, cfg, P, pl, prev, H, W, dev, chunk=1 << 17):
    ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    ys, xs = ys.reshape(-1), xs.reshape(-1)
    tot = 0.0
    for i in range(0, ys.numel(), chunk):
        f, c, s, v = tpnn.features(P, pl, prev, xs[i:i + chunk], ys[i:i + chunk], cfg)
        raw = net(f).double()
        tot += tpnn.nll_bits(raw, c.double(), s.double(), v.double(), cfg.K).sum().item()
    return tot


@torch.no_grad()
def evaluate(nets, cfg, dev, per_image=False):
    for n in nets: n.eval()
    tot = {"G": 0.0, "R": 0.0, "B": 0.0, "grey": 0.0}; n = 0; imgs = {}
    for f in sorted(glob.glob(f"{DEV}/*.ppm")):
        im = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"))).permute(2, 0, 1).contiguous().to(dev)
        H, W = im.shape[1:]
        P = tpnn.pad_canvas(im)
        row = {}
        for k, (pl, prev) in enumerate(tpnn.PLANES):
            row[tpnn.NAMES[k]] = plane_bits(nets[k], cfg, P, pl, prev, H, W, dev)
        g = torch.from_numpy(np.asarray(Image.open(f[:-4] + ".pgm").convert("L")))[None].contiguous().to(dev)
        row["grey"] = plane_bits(nets[0], cfg, tpnn.pad_canvas(g), 0, [], H, W, dev)
        for k in tot: tot[k] += row[k]
        imgs[os.path.basename(f)[:4]] = {k: v / (H * W) for k, v in row.items()}
        n += H * W
    for m in nets: m.train()
    r = {k: v / n for k, v in tot.items()}
    r["rgb"] = (tot["G"] + tot["R"] + tot["B"]) / (3 * n)
    r["grey_bytes"] = tot["grey"] / 8; r["rgb_bytes"] = (tot["G"] + tot["R"] + tot["B"]) / 8
    r["vs_truepix_grey"] = r["grey"] / (3733576 * 8 / (16 * 480000)) - 1
    r["vs_truepix_rgb"] = r["rgb"] / (7648814 * 8 / (16 * 480000 * 3)) - 1
    if per_image: r["images"] = imgs
    return r


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(sys.argv[1], map_location=dev)
    cfg = tpnn.Config(**ck["cfg"])
    nets = tpnn.build(cfg, dev)
    for n, sd in zip(nets, ck["nets"]): n.load_state_dict(sd)
    print(json.dumps(evaluate(nets, cfg, dev, per_image=True), indent=1))
