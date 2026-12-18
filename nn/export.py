"""Export a trained model to float32 .npy files for the C++ port.

  python nn/export.py nn/runs/<name>/model.pt nn/weights/<name>

Writes <plane>_l<i>_w.npy (out x in, row-major) and <plane>_l<i>_b.npy for every hidden layer, the
output layer as the last index, and config.json.
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tpnn

ck = torch.load(sys.argv[1], map_location="cpu")
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
cfg = tpnn.Config(**ck["cfg"])
meta = {"cfg": ck["cfg"], "planes": {}}
for k, sd in enumerate(ck["nets"]):
    name = tpnn.NAMES[k]
    nl = len(cfg.hidden)
    keys = [f"layers.{i}" for i in range(nl)] + ["out"]
    shapes = []
    for i, key in enumerate(keys):
        w = sd[key + ".weight"].float().numpy().astype(np.float32)
        b = sd[key + ".bias"].float().numpy().astype(np.float32)
        np.save(os.path.join(out, f"{name}_l{i}_w.npy"), w)
        np.save(os.path.join(out, f"{name}_l{i}_b.npy"), b)
        shapes.append(list(w.shape))
    meta["planes"][name] = {"channel": tpnn.PLANES[k][0], "earlier": tpnn.PLANES[k][1], "layers": shapes,
                            "inputs": tpnn.n_inputs(cfg, len(tpnn.PLANES[k][1]))}
meta["cur_offsets"] = tpnn.cur_offsets(cfg.R, cfg.C)
meta["prev_offsets"] = tpnn.prev_offsets(cfg.PR, cfg.PC)
json.dump(meta, open(os.path.join(out, "config.json"), "w"), indent=1)
print("wrote", out)
