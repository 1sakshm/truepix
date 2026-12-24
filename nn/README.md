# Offline-trained pixel predictor for Truepix (Phase 1)

A per-plane MLP, trained offline on DIV2K training photos, that turns a causal window of integer
pixels into a discretised mixture of logistics over 0..255. It is meant as extra inputs to
Truepix's mixer. Everything here is Python/PyTorch; `tpnn.py` is the reference for the C++ port.

Files:

- `tpnn.py`: padding, window offsets, features, MLP and loss (the definition to port)
- `train.py`: GPU training (all data on the GPU, one CUDA graph per step)
- `evaluate.py`: standalone code length on the 16 dev crops
- `export.py`: float32 `.npy` weights plus `config.json`
- `table.py`: results table over `runs/*/result.json`

## Planes and what each one sees

Coding order is G, R, B (`plane_order`). Grey images are coded exactly like G and use the G network.

| net | channel coded | earlier planes (in this order) |
|---|---|---|
| G | 1 | none |
| R | 0 | G |
| B | 2 | G, R |

## Canvas (padding): `pad_canvas`

This matches Truepix's `Canvas` with PAD=4 and LOOK=2. Read pixels as `m.at(x', y', plane)`:

- rows above the image (y < 0) and column x = -4 are 0;
- on row y, columns -3..-1 hold `at(0, y-1)`, or 128 on row 0;
- columns w..w+2 hold `at(w-1, y)`, and column w+3 is 0;
- rows h and h+1 copy row h-1, including its padding. Only earlier planes read them.

## Windows

The coded plane `cur_offsets(R, C)` lists (dx, dy) in this order: rows dy = -R..-1, each with
dx = -C..C, then row dy = 0 with dx = -C..-1.

An earlier plane `prev_offsets(PR, PC)` lists rows dy = -PR..+2, each with dx = -PC..+2, in raster
order. Under Truepix's LOOK=2 rule everything up to (x+2, y+2) is readable.

`test_tpnn.py` perturbs every pixel Truepix could not yet see
and confirms that the features don't change.

## Features (`features_flat`), all float32

```
W=at(x-1,y) N=at(x,y-1) NW=at(x-1,y-1) NE=at(x+1,y-1) WW=at(x-2,y) NN=at(x,y-2)   (coded plane)
c = (W + N) / 2
s = 2 + (|W-NW| + |N-NW| + |N-NE| + |W-WW| + |N-NN|) / 5      (norm "act")
s = 32                                                        (norm "fixed")
inputs, in order:
  for (dx,dy) in cur_offsets:   (at(x+dx, y+dy) - c) / s
  for each earlier plane q:
      qc = q.at(x, y)
      for (dx,dy) in prev_offsets:  (q.at(x+dx, y+dy) - qc) / s
      (qc - c) / s
  c / 128 - 1
  log(s) - 2
every input clamped to [-8, 8]
```

## Network

The network is Linear → leaky ReLU (slope 0.01) for each hidden layer, then Linear to 3K outputs.
Plain y = W x + b, with W stored as (out, in), so it's row-major. There is no normalisation layer.

## Output distribution

```
raw[0:K]    -> mixture logits (softmax)
raw[K:2K]   -> mu_k = c + s * raw
raw[2K:3K]  -> log scale_k = clamp(log(s) + raw, log 0.05, log 200)
P(v) = sum_k pi_k * [sigmoid((v+0.5-mu_k)/scale_k) - sigmoid((v-0.5-mu_k)/scale_k)]
       with the lower CDF taken as 0 at v = 0 and the upper as 1 at v = 255.
```

In training, a bin whose mass falls below 1e-5 uses the logistic density at v instead, which is
numerically safe. The C++ port should compute the exact CDF differences, as it already does.

## Training

- Data: the 48 DIV2K training photos in `truepix-bench/images/nettrain` (134 Mpx). Dihedral
  variants 0 and 5 (identity, and h-flip then transpose) are each padded once and kept on the GPU.
  No 0801-0900 image is used, and the script asserts this.
- Each step samples 131072 pixels uniformly over all images, for each of the three planes.
  Training uses Adam with lr 2e-3 on a cosine schedule over the time budget down to 1%, grad-norm
  clip 1.0, and bf16 autocast for the MLP, with the loss in fp32.
- Speed on the RTX 3050 Laptop: about 12 steps/s at 155k MACs (1.6 M samples/s per plane), with the
  GPU at 100%.

## Results (16 dev crops, bits per sample)

Truepix today: grey 3.889 bpp, colour 2.656 bpsp. "MACs" is the largest of the three nets (B).

RESULTS_TABLE

## Reproduce

```
UV_CACHE_DIR=D:/Downloads/uvcache uv venv nn/.venv
uv pip install --python nn/.venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python nn/.venv/Scripts/python.exe numpy pillow
nn/.venv/Scripts/python.exe nn/train.py --name win4 --minutes 30 --R 4 --C 4 --PR 3 --PC 3
nn/.venv/Scripts/python.exe nn/evaluate.py nn/runs/win4/model.pt
nn/.venv/Scripts/python.exe nn/export.py nn/runs/win4/model.pt D:/Downloads/truepix-bench/offnet/win4
```
