"""Train the G, R|G and B|G,R predictors on random pixels of training photos, on the GPU.

  python nn/train.py --name base --minutes 30 [--R 3 --C 3 --PR 2 --PC 2 --hidden 256,256,256 --K 5 --norm act]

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


def train_files():
    files = sorted(f for g in TRAIN_GLOBS for f in glob.glob(g))
    for f in files:  # never train on DIV2K 0801-0900
        n = int(os.path.basename(f)[:4])
        assert not (801 <= n <= 900), f
    return files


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
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--imgs", type=int, default=4, help="images per step")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noaug", action="store_true", help="no dihedral augmentation; pad every image once (fast on CPU)")
    ap.add_argument("--allow-cpu", action="store_true", help="permit training on the CPU (slow, and the CPU is shared)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    if dev.type != "cuda":
        if not a.allow_cpu:
            sys.exit("ERROR: CUDA is not available (torch.cuda.is_available() = %s). Refusing to train on the CPU; pass --allow-cpu to override." % torch.cuda.is_available())
        print("WARNING: TRAINING ON THE CPU, NOT THE GPU", file=sys.stderr, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = tpnn.Config(a.R, a.C, a.PR, a.PC, [int(h) for h in a.hidden.split(",")], a.K, a.norm)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", a.name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.txt"), "a")

    def say(*s):
        msg = " ".join(str(x) for x in s)
        print(msg, flush=True)
        log.write(msg + "\n"); log.flush()

    files = train_files()
    imgs = [torch.from_numpy(np.asarray(Image.open(f).convert("RGB"))).permute(2, 0, 1).contiguous().to(dev) for f in files]
    padded = [tpnn.pad_canvas(im).to(torch.uint8) for im in imgs] if a.noaug else None
    if a.noaug:  # keep only the padded copies; the originals become zero-memory shape holders
        imgs = [torch.zeros(1, dtype=torch.uint8, device=dev).expand(*im.shape) for im in imgs]
    npx = np.array([im.shape[1] * im.shape[2] for im in imgs], dtype=np.float64)
    say(f"{len(imgs)} training images, {npx.sum() / 1e6:.1f} Mpx, device {torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}")
    nets = tpnn.build(cfg, dev)
    params = [p for n in nets for p in n.parameters()]
    opt = torch.optim.Adam(params, lr=a.lr)
    say("config", json.dumps(cfg.dict()), "inputs", [n.layers[0].in_features for n in nets], "MACs", [n.macs() for n in nets])
    per = a.batch // a.imgs
    rng = np.random.default_rng(a.seed)
    t0 = time.time(); budget = a.minutes * 60; step = 0; acc = np.zeros(3); accn = 0
    while True:
        el = time.time() - t0
        if el > budget:
            break
        lr = a.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * el / budget)))
        for gr in opt.param_groups:
            gr["lr"] = lr
        feats = [[] for _ in range(3)]; cs = [[] for _ in range(3)]
        for _ in range(a.imgs):
            j = rng.choice(len(imgs), p=npx / npx.sum())
            im = imgs[j]
            t = rng.integers(8) if not a.noaug else 0  # dihedral augmentation: any transformed photo is still a photo
            if t & 1: im = im.flip(2)
            if t & 2: im = im.flip(1)
            if t & 4: im = im.transpose(1, 2)
            P = padded[j] if a.noaug else tpnn.pad_canvas(im)
            H, W = im.shape[1], im.shape[2]
            xs = torch.randint(0, W, (per,), device=dev); ys = torch.randint(0, H, (per,), device=dev)
            for k, (pl, prev) in enumerate(tpnn.PLANES):
                f, c, s, v = tpnn.features(P, pl, prev, xs, ys, cfg)
                feats[k].append(f); cs[k].append((c, s, v))
        loss = 0; bits = []
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            for k, net in enumerate(nets):
                f = torch.cat(feats[k]); c = torch.cat([z[0] for z in cs[k]]); s = torch.cat([z[1] for z in cs[k]]); v = torch.cat([z[2] for z in cs[k]])
                raw = net(f)
                b = tpnn.nll_bits(raw, c, s, v, cfg.K).mean()
                loss = loss + b; bits.append(b.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        acc += np.array([b.item() for b in bits]) if step % 50 == 0 else 0
        accn += step % 50 == 0
        step += 1
        if step % 2000 == 0:
            say(f"step {step} {el / 60:.1f} min lr {lr:.2e} train bits G/R/B {acc[0] / accn:.4f} {acc[1] / accn:.4f} {acc[2] / accn:.4f}")
            acc[:] = 0; accn = 0
        if step % 20000 == 0:
            torch.save({"cfg": cfg.dict(), "nets": [n.state_dict() for n in nets]}, os.path.join(out, "model.pt"))
    torch.save({"cfg": cfg.dict(), "nets": [n.state_dict() for n in nets]}, os.path.join(out, "model.pt"))
    say(f"trained {step} steps ({step * a.batch / 1e9:.2f} G samples per plane) in {(time.time() - t0) / 60:.1f} min")
    r = evaluate(nets, cfg, dev)
    say("DEV", json.dumps(r))
    json.dump({"cfg": cfg.dict(), "macs": [n.macs() for n in nets], "steps": step, "minutes": a.minutes, "dev": r},
              open(os.path.join(out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
