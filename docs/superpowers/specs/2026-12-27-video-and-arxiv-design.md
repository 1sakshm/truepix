# Truepix explainer video and arXiv paper: design

Approved 2026-12-27 ("make it").

## Intent

Two deliverables for Truepix Max:

1. An explainer video that someone with no technical background can follow, but that names the real
   techniques (context mixing, arithmetic coding, bits per sample, logistic mixing, bit-exact floating
   point) so experts see the depth. Mainly for pitching Truepix and for credibility. Many diagrams and
   animations. Must not look purple or blue ("looks AI").
2. The Truepix Max paper (`paper/hybrid`) polished for arXiv submission.

## Goals

- Video: ~4 minutes, 1920x1080, 60 fps, landscape (YouTube / website). Calm synthesized voiceover,
  burned-in captions, quiet original music. Every number on screen matches the paper.
- Paper: arXiv-ready look and source bundle; validation-set result added; "preliminary draft" label
  removed; AI-assistance disclosure; figures in the same palette as the video.

## Non-goals / anti-goals

- No purple, violet, indigo or blue anywhere (no blue-to-purple gradients, no neon glows).
- No overclaiming: dev-set results stay labelled as such; the video says it is slow.
- No stock footage, no third-party music or images that need a licence. DIV2K photos are not shown
  in the video (academic-use dataset); the video uses procedurally drawn images instead.
- Nothing is pushed or published without asking.

## Palette (shared by video and paper)

| Role | Colour |
|---|---|
| Paper / background | `#F4EFE6` warm off-white |
| Ink | `#1F1B16` |
| Accent (Truepix) | `#C8553D` burnt orange |
| Exact / good | `#5B7F5B` sage green |
| Error / bad | `#A23B2A` brick red |
| Secondary | `#D9A441` ochre, `#8C7B6B` warm grey |

## Approaches considered (video)

- **Manim Community, scripted in Python (chosen).** Built for animated technical diagrams, typesets
  LaTeX, renders deterministically from code, fits the existing Python tooling.
- Hand-written frame renderer (Pillow/Cairo + ffmpeg): full control, but every tween, easing and text
  layout would be rebuilt by hand.
- Browser animation captured headless (Motion Canvas / HTML): good typography, but brittle capture
  on this laptop and harder audio sync.

Voice: Kokoro-82M (Apache-2.0) run locally; fallback Windows SAPI. Music: synthesized in numpy.

## Video storyboard (scene list)

1. Cold open: an archive photo, "every pixel back, exactly" vs a lossy JPEG with a visible error map.
2. Pixels are numbers: zoom into a grid, values 0-255, R/G/B planes, bits per sample.
3. Prediction: neighbours W, N, NW, NE; guess, residual; residual histogram is peaked.
4. Many predictors, context mixing: experts vote, logistic mixer weights, APM refinement.
5. Arithmetic coding: an interval shrinking by probability; confident = fewer bits.
6. Learned offline + learned online: GPU-trained MLP gives a logistic mixture as extra mixer inputs;
   online networks and least squares adapt per photo.
7. Bit-exact floating point: encoder and decoder must agree to the last bit; no FMA, fixed summation
   order, own exp/log; three planes on three threads.
8. Results: bar race vs paq8px -8/-8L, BMF, JPEG XL e10, PNG etc. (dev crops), validation result if
   ready, every file decoded exactly.
9. Honest limits: ~200 s per megapixel; for archives, not phones.
10. Close: name, site, paper.

## Paper changes

- New title block, abstract box, palette-coloured section rules, consistent figure style.
- Redraw TikZ/pgfplots figures in the palette; keep content.
- Add validation-set results (Truepix Max vs paq8px -8 on DIV2K 0801-0824 full size) when the
  background run finishes; macros until then.
- Drop "preliminary draft"; add AI-assistance statement; data-licence note (DIV2K academic use).
- `arxiv/` bundle: flattened source, .bbl included, figures compiled, builds with pdflatex.

## Left to the builder

Scene timing, exact narration wording, typography choices within the palette, music style.
