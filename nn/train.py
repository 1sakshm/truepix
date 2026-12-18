"""Train the G, R|G and B|G,R predictors on random pixels of training photos, on the GPU.

  python nn/train.py --name base --minutes 30 [--R 3 --C 3 --PR 2 --PC 2 --hidden 256,256,256 --K 5 --norm act]

All training images (and their dihedral variants) are padded once and kept on the GPU in one flat
buffer. Each step samples pixels uniformly over all of them, gathers the windows and runs
forward/backward/Adam, all inside one captured CUDA graph, so the busy CPU only replays the graph.
Learning rate follows a cosine over the time budget. Evaluates on the dev crops at the end.
"""
import argparse, glob, json, math, os, sys, time
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tpnn
from evaluate import evaluate

TRAIN_GLOBS = ["D:/Downloads/truepix-bench/images/nettrain/*.png", "D:/Downloads/truepix-bench/images/nntrain/*.png"]
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


def train_files():
    files = sorted(f for g in TRAIN_GLOBS for f in glob.glob(g))
    for f in files:  # never train on DIV2K 0801-0900
        n = int(os.path.basename(f)[:4])
        assert not (801 <= n <= 900), f
    return files


def load_rgb(f):
    """Decoded image, cached as .npy (PNG decoding is slow while the CPU is busy)."""
    os.makedirs(CACHE, exist_ok=True)
    c = os.path.join(CACHE, os.path.basename(f) + ".npy")
    if not os.path.exists(c):
        np.save(c, np.asarray(Image.open(f).convert("RGB")))
    return np.load(c)


def variant(im, t):
    # dihedral augmentation: any flipped or transposed photo is still a photo, coded in raster order
    if t & 1: im = im.flip(2)
    if t & 2: im = im.flip(1)
    if t & 4: im = im.transpose(1, 2)
    return im.contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--R", type=int, default=3)
    ap.add_argument("--C", type=int, default=3)
    ap.add_argument("--PR", type=int, default=2)
    ap.add_argument("--PC", type=int, default=2)
    ap.add_argument("--hidden", default="256,256,256")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--norm", default="act")
    ap.add_argument("--batch", type=int, default=131072)
    ap.add_argument("--variants", default="0,5", help="dihedral variants kept on the GPU (bit0 hflip, bit1 vflip, bit2 transpose)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nograph", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="permit training on the CPU (slow, and the CPU is shared)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    if not torch.cuda.is_available():
        if not a.allow_cpu:
            sys.exit("ERROR: CUDA is not available (torch.cuda.is_available() = False). Refusing to train on the CPU; pass --allow-cpu to override.")
        print("WARNING: TRAINING ON THE CPU, NOT THE GPU", file=sys.stderr, flush=True)
        a.nograph = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = tpnn.Config(a.R, a.C, a.PR, a.PC, [int(h) for h in a.hidden.split(",")], a.K, a.norm)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", a.name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.txt"), "a")

    def say(*s):
        msg = " ".join(str(x) for x in s)
        print(msg, flush=True)
        log.write(msg + "\n"); log.flush()

    # One flat uint8 buffer (3, L) holding every padded canvas end to end.
    files = train_files()
    variants = [int(t) for t in a.variants.split(",")]
    chunks, offs, Ws, Wps, npx = [], [], [], [], []
    L = 0
    for f in files:
        im0 = torch.from_numpy(load_rgb(f)).permute(2, 0, 1).to(dev)
        for t in variants:
            im = variant(im0, t)
            P = tpnn.pad_canvas(im).to(torch.uint8)
            chunks.append(P.reshape(3, -1)); offs.append(L); L += P.shape[1] * P.shape[2]
            Ws.append(im.shape[2]); Wps.append(P.shape[2]); npx.append(im.shape[1] * im.shape[2])
            del P
        del im0
    buf = torch.cat(chunks, 1); del chunks
    torch.cuda.empty_cache()
    off_t = torch.tensor(offs, device=dev); W_t = torch.tensor(Ws, device=dev); Wp_t = torch.tensor(Wps, device=dev)
    cum = torch.tensor(np.cumsum(npx), device=dev); start = cum - torch.tensor(npx, device=dev)
    total = int(sum(npx))
    say(f"{len(files)} training images x {len(variants)} variants, {total / 1e6:.1f} Mpx on the GPU ({buf.numel() / 1e9:.2f} GB), "
        f"device {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}")

    nets = tpnn.build(cfg, dev)
    params = [p for n in nets for p in n.parameters()]
    lr_t = torch.tensor(a.lr, device=dev)
    opt = torch.optim.Adam(params, lr=lr_t if not a.nograph else a.lr, capturable=not a.nograph)
    say("config", json.dumps(cfg.dict()), "inputs", [n.layers[0].in_features for n in nets], "MACs", [n.macs() for n in nets],
        "batch", a.batch)
    bits_acc = torch.zeros(3, device=dev)

    def step():
        u = torch.randint(0, total, (a.batch,), device=dev)
        j = torch.searchsorted(cum, u, right=True)
        loc = u - start[j]
        W = W_t[j]; Wp = Wp_t[j]
        y = loc // W; x = loc - y * W
        base = off_t[j] + (y + tpnn.PAD) * Wp + x + tpnn.PAD
        loss = 0
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda", cache_enabled=False):
            for k, (pl, prev) in enumerate(tpnn.PLANES):
                f, c, s, v = tpnn.features_flat(buf, pl, prev, base, Wp, cfg)
                b = tpnn.nll_bits(nets[k](f), c, s, v, cfg.K).mean()
                loss = loss + b
                bits_acc[k] += b.detach()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        opt.step()
        opt.zero_grad(set_to_none=False)

    if not a.nograph:
        for p in params: p.grad = torch.zeros_like(p)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3): step()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        run = graph.replay
    else:
        run = step
    bits_acc.zero_()
    say(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if dev.type == "cuda" else "")

    def save():
        torch.save({"cfg": cfg.dict(), "nets": [n.state_dict() for n in nets]}, os.path.join(out, "model.pt"))

    t0 = time.time(); budget = a.minutes * 60; step_n = 0; last = 0
    while True:
        el = time.time() - t0
        if el > budget:
            break
        lr = a.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * el / budget)))
        if a.nograph:
            for gr in opt.param_groups: gr["lr"] = lr
        else:
            lr_t.fill_(lr)
        run()
        step_n += 1
        if step_n % 500 == 0:
            b = (bits_acc / (step_n - last)).tolist(); bits_acc.zero_(); last = step_n
            say(f"step {step_n} {el / 60:.1f} min lr {lr:.2e} train bits G/R/B {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}")
        if step_n % 5000 == 0:
            save()
    save()
    mins = (time.time() - t0) / 60
    say(f"trained {step_n} steps ({step_n * a.batch / 1e9:.2f} G samples per plane) in {mins:.1f} min")
    r = evaluate(nets, cfg, dev)
    say("DEV", json.dumps(r))
    json.dump({"cfg": cfg.dict(), "macs": [n.macs() for n in nets], "steps": step_n, "batch": a.batch, "minutes": mins,
               "variants": variants, "dev": r}, open(os.path.join(out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
