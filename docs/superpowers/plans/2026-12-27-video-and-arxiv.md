# Truepix explainer video and arXiv paper: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** A ~4 min 1080p60 explainer video and an arXiv-ready Truepix Max paper, in one warm palette.

**Architecture:** Video lives outside the repo in `D:\Downloads\truepix-video` (its own uv project):
Manim scenes render silent clips, Kokoro TTS renders narration per scene, numpy synthesizes music,
ffmpeg assembles clips + voice + music + burned captions. Scene durations are driven by narration
length. The paper stays in `paper/hybrid`; a style file carries the palette; `arxiv/` holds the bundle.

**Tech Stack:** Python 3.12, uv, manim (Community), kokoro (Apache-2.0), numpy, ffmpeg 9, MiKTeX pdflatex/latexmk.

**Spec:** `docs/superpowers/specs/2026-12-27-video-and-arxiv-design.md`

## Global Constraints

- Palette only: bg `#F4EFE6`, ink `#1F1B16`, accent `#C8553D`, good `#5B7F5B`, bad `#A23B2A`, ochre `#D9A441`, warm grey `#8C7B6B`. No purple, violet, indigo or blue.
- Every number on screen comes from `benchmarks/results/codecs-dev.json` or `paper/hybrid/numbers.tex`.
- No DIV2K images in the video; procedural images only. No third-party music.
- No AI attribution in commits. Nothing pushed or published without asking.
- Large files on D:, uv cache on D: (`UV_CACHE_DIR=D:/Downloads/.uvcache`).

## Review Focus

- Captions out of sync with voice when a scene's animation is shorter than its narration: scene length = max(anim, voice + 0.6 s).
- A colour outside the palette sneaking in through Manim defaults (BLUE/YELLOW defaults on Axes, MathTex): set config defaults globally and grep the scene code for named Manim colours.
- Numbers drifting from the paper: load from the JSON, never hard-code.
- Validation run not finished when the paper is built: macros render "[pending]" and the build still succeeds.
- arXiv bundle failing on arXiv's TeX (missing .bbl, pgfplots externals, absolute paths): build the bundle in a clean temp dir with only its own files.

---

### Task 1: Video toolchain
- [ ] uv project in `D:\Downloads\truepix-video` with manim, kokoro, soundfile, numpy; render a 2 s test scene in the palette; synthesize one test line with Kokoro (voice `bm_george` or `am_michael`); verify with ffprobe (1920x1080, 60 fps) and listen-free check (duration > 0, RMS > 0.01).

### Task 2: Narration script + voice
- [ ] `script.py`: list of scenes, each with narration text. `voice.py`: renders `audio/sNN.wav`, writes `audio/durations.json`. Verify every file exists and total 3:30–4:30.

### Task 3: Scenes 1–10
- [ ] `scenes/common.py` (palette, fonts, helpers, `fit(duration)`), one file per scene reading `durations.json` so each scene lasts its narration. Render each at low quality for a visual check (frame grabs), then final quality.

### Task 4: Music + assembly
- [ ] `music.py` (original ambient loop, -24 LUFS-ish under voice), `captions.py` (SRT from script + durations), `assemble.py` (concat, mix, burn captions). Verify final mp4: duration, streams, frame grabs from each scene.

### Task 5: Paper restyle
- [ ] `paper/hybrid/truepix.sty` with palette + title block; restyle figures; remove "preliminary draft"; AI statement; data note. latexmk rc=0, no undefined refs, page images checked.

### Task 6: Validation results into paper
- [ ] When `valrun/val.log` reports, add `val*` macros and a short results paragraph/table; rebuild.

### Task 7: arXiv bundle
- [ ] `paper/hybrid/make_arxiv.py` → `arxiv/truepix-arxiv.tar.gz` with tex, sty, bbl, inputs; verify it builds with pdflatex in a clean temp dir.
