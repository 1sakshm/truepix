# Truepix

A lossless image codec for archiving. Every pixel comes back exactly.

This source is **Truepix Max**, the build that goes for the smallest file. On the 32 photo crops it
was developed on, its files were smaller than paq8px's, the leader of the Lossless Photo Compression
Benchmark, and than every other codec we could run:

| Dev crops: 16 grey + 16 colour, DIV2K 0825-0840 | Grey, bits per pixel | Colour, bits per sample | Colour encode, s/MP |
|---|---|---|---|
| **Truepix Max** | **3.851** | **2.622** | 268 |
| paq8px v218 -8L | 3.875 (+0.63%) | 2.645 (+0.87%) | 1,282* |
| paq8px v218 -8 | 3.878 (+0.70%) | 2.650 (+1.07%) | 611 |
| BMF 2.01 -s | 3.981 (+3.39%) | 2.791 (+6.44%) | 11 |
| JPEG XL 0.13 -e 10 | 4.159 (+8.01%) | 2.946 (+12.35%) | 74 |
| WebP 1.6 lossless | 4.401 (+14.30%) | 3.238 (+23.49%) | 58 |
| PNG (oxipng -o max) | 4.704 (+22.15%) | 4.347 (+65.78%) | 4.5 |

\* Timed while other jobs ran; the other times were taken with the laptop otherwise idle.

Truepix Max was smaller than paq8px -8 on all 16 grey crops and 15 of 16 colour crops, and every
Truepix file decoded back exactly, as did every paq8px -8 file. These are the crops it was tuned on, so the lead still has to
be confirmed on photos it has not seen. The method is in
[`paper/hybrid/paper.pdf`](paper/hybrid/paper.pdf).

The earlier, faster build (commit `60d6513`, the one the website runs) was tested on 24 photos kept
back until its code was frozen:

| Final test: 24 unseen DIV2K photos | Total size | Compared with Truepix |
|---|---|---|
| Truepix (fast build) | 69.8 MB | |
| JPEG XL effort 10 | | 3.62% larger |
| FLIF | | 9.28% larger |
| WebP lossless | | 16.48% larger |
| PNG | | 58.22% larger |

It won on all 24 images. Two earlier test sets gave leads of 4.28% and 4.29%. That method and
those results are in [`paper/paper.pdf`](paper/paper.pdf).

## Against every codec we could run

![Truepix Max against 25 other lossless codec settings on the 32 dev crops](benchmarks/results/codecs-dev.png)

The full tables are in [`benchmarks/results/codecs-dev.md`](benchmarks/results/codecs-dev.md) and
the raw numbers in [`codecs-dev.json`](benchmarks/results/codecs-dev.json). Every codec ran on the
same laptop (AMD Ryzen 7 5800HS), one file at a time, and every output except paq8px's was decoded
and compared pixel for pixel. Things to know when reading them:

- GraLIC 1.11's grey mode decodes 5 of the 16 grey crops wrongly, so its grey size doesn't count.
  Its colour mode is exact.
- paq8px -8's files were decoded and matched on all 32 crops; it decodes at the speed it encodes.
  The -8L files were only encoded. Times for paq8px -8 were taken on the idle laptop; most of
  the others while other jobs ran.
- Truepix uses up to three threads on colour images, JPEG XL and AVIF use several, and most of the
  others use one.
- Not run: cmix, which needs about 24 GB of memory, and paq8px -9L, which needs 4.2 GB. On the
  public LPCB table paq8px is about 2% smaller than cmix on photos.

## Usage

Build the codec, then use the command-line tool:

```
g++ -std=c++17 -O3 -mavx2 -ffp-contract=off -static truepix-core.cpp -o truepix-core.exe

uv run truepix compress photo.png            # writes photo.tpix
uv run truepix compress photo.png --verify   # also decodes it and compares every pixel
uv run truepix decompress photo.tpix         # writes photo.png
uv run truepix compress photo.jpg            # keeps the JPEG's own data
uv run truepix decompress photo.tpix         # rebuilds photo.jpg byte for byte
```

The build picks up `truepix-prior.h` and `truepix-offnet.h` from the source folder by itself.

JPEGs have their own path. Measured with the fast build: on 24 unseen photos at quality 85, Truepix saved 21.84% and JPEG XL's own
JPEG recompression saved 16.40%, and every file came back byte for byte. Truepix won all 96 tests,
across quality 75, 85, 95 and progressive files. Arithmetic-coded or truncated JPEGs can't be
rebuilt, so those store pixels instead and the tool tells you.

On Linux or macOS, build without `-static` and with `-pthread`, and name the file
`truepix-core`. Without AVX2, leave out `-mavx2`; the files are the same, but it runs slower. Keep
`-ffp-contract=off`: without it, files may not decode on other builds. Set `TRUEPIX_CORE` to use
a codec stored somewhere else.

## What Truepix Max adds

Truepix codes each sample as a series of binary decisions. Dozens of predictors and context models
each estimate the next bit, and small online neural mixers combine their estimates before an
arithmetic coder writes them out. The decoder runs the same models, so it gets every pixel back.
Truepix Max adds two things to the fast build's design:

- **A network trained offline.** A multilayer perceptron (3 layers of 256, about 165,000
  multiply-adds per pixel) learned on DIV2K training photos to predict each pixel from the pixels
  around it and from the colour planes already coded. Its predicted distribution becomes six
  more inputs to the mixers. Its weights are fixed and stored in `truepix-offnet.h` as float bit
  patterns, so every build reads the same values. On its own it saved about 1% over the codec
  without it.
- **Mixers that start trained.** `truepix-prior.h` holds mixer weights learned by coding training
  crops, so the mixers don't start from scratch on every image.

Nothing from the scored DIV2K images (0801-0900) was used for training. Rebuild the headers with:

```
uv run python benchmarks/make_prior.py                  # mixer starting weights -> truepix-prior.h
python nn/train.py --name win4 --R 4 --C 4 --PR 3 --PC 3   # offline network, on a GPU (nn/README.md)
python nn/export.py nn/runs/win4/model.pt nn/runs/win4/export
uv run python benchmarks/offnet_header.py nn/runs/win4/export   # -> truepix-offnet.h
```

## Reproduce the benchmarks

Everything lives under `$TRUEPIX_BENCH` (default `~/truepix-bench`); results are cached per file,
so interrupted runs resume.

```
uv run python benchmarks/bench.py setup                     # DIV2K, paq8px, JPEG XL; makes the crops
uv run python benchmarks/bench.py run dev                   # Truepix on the 32 dev crops, with decode check
uv run python benchmarks/bench.py run dev --only paq8px-8 --jobs 1 --verify-paq
uv run python benchmarks/codecs.py setup                    # the other rivals (Windows builds)
uv run python benchmarks/codecs.py run                      # encode, time, decode and compare each
uv run python benchmarks/codecs.py export --out benchmarks/results/codecs-dev.json
uv run python benchmarks/codecs.py table                    # Markdown tables
uv run python benchmarks/codec_figure.py                    # the comparison image
```

Run memory-hungry codecs one at a time: paq8px -8 needs 2.4 GB.

## Browser build

The website runs the real codec on the visitor's device. It runs the fast build, because Truepix
Max would take minutes per photo in a browser. To rebuild `site/truepix.wasm`, check out commit
`60d6513` and use Clang through Zig. The files it writes match that commit's native build.

```
python -m ziglang c++ -std=c++17 -O3 -msimd128 -ffp-contract=off -fno-exceptions -DTRUEPIX_SERIAL \
  -DTRUEPIX_WASM -mexec-model=reactor -target wasm32-wasi -Wl,--max-memory=2147483648 -s \
  truepix-core.cpp -o site/truepix.wasm
```

The page runs one worker per tile, so a 16-megapixel image takes about 7 minutes on an 8-core laptop.

## Limits

- **Speed:** Truepix Max is slow. On an 800×600 colour crop it takes about 2 minutes to encode
  and 2.5 to decode on an 8-core laptop (268 and 302 seconds per megapixel); grey crops take about
  1.5 minutes each way. Alone on the idle laptop, paq8px -8 took 611 seconds per megapixel on colour
  and 88 on grey, so it is about twice as fast as Truepix Max on grey and about 2.3 times slower on
  colour, where Truepix Max uses three threads to its one. Large
  images are split into tiles across cores, which this build hasn't been timed on yet. The fast
  build (commit `60d6513`) encodes a 3-megapixel photo in about 12 seconds.
- **Pixels only, unless the input is a JPEG:** PNG colour profiles and other metadata are not stored. A JPEG keeps everything, because the whole file comes back.
- **Formats:** 8-bit grey or RGB, with or without alpha. Other images are refused, not converted.
- **File format:** not stable yet, so keep your originals until it is. This build writes TPX2, which codes the colour planes side by side on separate threads; it can't read TPX1 files from earlier builds or from the website, which still writes TPX1.
- **Unseen photos:** Truepix Max has only been measured on the crops it was tuned on. Full-size
  validation photos and a locked set of 12 that has never been opened come next.
- **cmix** has not been measured; it needs about 24 GB of memory.
- **Testing:** files were byte-identical across GCC, Clang, 32-bit x86 and WebAssembly on x86-64
  Windows. ARM64 compiles but has never been run.
- **Not independently replicated.** The raw results and scripts are in `paper/`. They use the
  working name PXM.

## Tests

```
uv run pytest
```
