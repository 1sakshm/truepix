"""Truepix against every other lossless image codec we could run, with timing and a decode check.

    uv run python benchmarks/codecs.py setup             # download the rival codecs (Windows builds)
    uv run python benchmarks/codecs.py run [CODEC ...]   # encode, time, decode and compare every dev crop
    uv run python benchmarks/codecs.py list              # the codecs and their command lines
    uv run python benchmarks/codecs.py export --truepix SHA16   # totals and per-file results as JSON
    uv run python benchmarks/codecs.py table results/codecs-dev.json   # Markdown tables from an export
    uv run python benchmarks/codecs.py latex results/codecs-dev.json   # the paper's table (paper/hybrid/codecs.tex)

Each codec runs on one file at a time, so timings don't disturb each other. Results are cached
per codec and file hash under $TRUEPIX_BENCH/cache_codecs, so an interrupted run resumes.
Truepix and paq8px come from bench.py's own cache (same files, same machine).

The specialist image codecs (GraLIC, BMF, EMMA, ...) are Windows executables; on Linux run them
under Wine or leave them out.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

HOME = bench.HOME
DEV = bench.IMAGES / "dev"
T = bench.TOOLS
ICB = T / "icb" / "codec"  # github.com/WangXuan95/Image-Compression-Benchmark, codec/
JXL = T / "jxl" / "x64-windows-static" / "bin"
WEBP = T / "webp" / "libwebp-1.6.0-windows-x64" / "bin"
AVIF = T / "avif"
OXI = T / "oxipng" / "oxipng-10.2.1-x86_64-pc-windows-msvc" / "oxipng.exe"
CACHE = HOME / "cache_codecs"
DOWNLOADS = {  # folder under tools/: release archive
    "jxl": "https://github.com/libjxl/libjxl/releases/download/v0.13.0/jxl-x64-windows-static.zip",
    "webp": "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0-windows-x64.zip",
    "avif": "https://github.com/AOMediaCodec/libavif/releases/download/v1.4.2/windows-artifacts.zip",
    "oxipng": "https://github.com/shssoichiro/oxipng/releases/download/v10.2.1/oxipng-10.2.1-x86_64-pc-windows-msvc.zip",
}
ICB_GIT = "https://github.com/WangXuan95/Image-Compression-Benchmark"
WORK = HOME / "work_codecs"


def codec(enc, dec, note, *, inp="pnm", cext="", dext=None, only=None, stdout=False):
    """{i} input, {c} compressed, {d} decoded. dec=None means the compressed file is itself an image."""
    return dict(enc=enc, dec=dec, note=note, inp=inp, cext=cext, dext=dext, only=only, stdout=stdout)


CODECS = {
    "gralic": codec([ICB / "GRALIC/Gralic111d.exe", "c", "{c}", "{i}"], [ICB / "GRALIC/Gralic111d.exe", "d", "{c}", "{d}"], "GraLIC 1.11 demo"),
    "bmf": codec([ICB / "BMF/BMF.exe", "-O{c}", "{i}"], [ICB / "BMF/BMF.exe", "-pnm", "-O{d}", "{c}"], "BMF 2.01", cext=".bmf", dext=".pnm"),
    "bmf-s": codec([ICB / "BMF/BMF.exe", "-s", "-O{c}", "{i}"], [ICB / "BMF/BMF.exe", "-pnm", "-O{d}", "{c}"], "BMF 2.01 -s", cext=".bmf", dext=".pnm"),
    "lea": codec([ICB / "LEA/clea.exe", "{i}", "{c}"], [ICB / "LEA/dlea.exe", "{c}", "{d}"], "LEA 0.6b", only=".ppm"),
    "emma": codec([ICB / "EMMA/emma_c.exe", "{i}", "{c}"], [ICB / "EMMA/emma_d.exe", "{c}", "{d}"], "EMMA", only=".ppm"),
    "nbli": codec([ICB / "NBLI/NBLI.exe", "-fga", "{i}", "-o", "{c}"], [ICB / "NBLI/NBLI.exe", "-f", "{c}", "-o", "{d}"], "NBLI 0.4 -ga"),
    "halic": codec([ICB / "HALIC/HALIC072e.exe", "{i}", "{c}"], [ICB / "HALIC/HALIC072d.exe", "{c}", "{d}"], "HALIC 0.7.2"),
    "qlic2": codec([ICB / "QLIC2/QLIC2.exe", "c", "{c}", "{i}"], [ICB / "QLIC2/QLIC2.exe", "d", "{c}", "{d}"], "QLIC2", only=".ppm"),
    "flic": codec([ICB / "FLIC/FLIC.exe", "c", "{c}", "{i}"], [ICB / "FLIC/FLIC.exe", "d", "{c}", "{d}"], "FLIC 2.1", only=".ppm"),
    "bim": codec([ICB / "BIM/bim.exe", "c", "{i}", "{c}"], [ICB / "BIM/bim.exe", "d", "{c}", "{d}"], "BIM 0.3", only=".ppm"),
    "mrp": codec([ICB / "MRP/mrp_enc.exe", "{i}", "{c}"], [ICB / "MRP/mrp_dec.exe", "{c}", "{d}"], "MRP 0.5", only=".pgm"),
    "jxl-e7": codec([JXL / "cjxl.exe", "{i}", "{c}", "-d", "0", "-e", "7", "--quiet"], [JXL / "djxl.exe", "{c}", "{d}", "--quiet"], "JPEG XL 0.13 lossless, default effort", cext=".jxl", dext=".pnm"),
    "jxl-e9": codec([JXL / "cjxl.exe", "{i}", "{c}", "-d", "0", "-e", "9", "--quiet"], [JXL / "djxl.exe", "{c}", "{d}", "--quiet"], "JPEG XL 0.13 -e 9", cext=".jxl", dext=".pnm"),
    "jxl-e10": codec([JXL / "cjxl.exe", "{i}", "{c}", "-d", "0", "-e", "10", "--quiet"], [JXL / "djxl.exe", "{c}", "{d}", "--quiet"], "JPEG XL 0.13 -e 10", cext=".jxl", dext=".pnm"),
    "webp": codec([WEBP / "cwebp.exe", "-quiet", "-lossless", "-z", "9", "-metadata", "none", "{i}", "-o", "{c}"], [WEBP / "dwebp.exe", "-quiet", "{c}", "-ppm", "-o", "{d}"], "WebP 1.6 lossless -z 9", inp="png", cext=".webp", dext=".ppm"),
    "avif": codec([AVIF / "avifenc.exe", "-l", "-s", "0", "{i}", "{c}"], [AVIF / "avifdec.exe", "{c}", "{d}"], "AVIF (libavif 1.4.2) lossless, speed 0", inp="png", cext=".avif", dext=".png"),
    "jp2": codec(["opj_compress", "-i", "{i}", "-o", "{c}"], ["opj_decompress", "-i", "{c}", "-o", "{d}"], "JPEG 2000 (OpenJPEG) reversible", cext=".jp2"),
    "jpegls": codec([ICB / "JPEG-LS/JPEGLSenc.exe", "{i}", "-o{c}"], [ICB / "JPEG-LS/JPEGLSdec.exe", "-P", "{c}", "-o{d}"], "JPEG-LS (HP LOCO-I)", cext=".jls"),
    "png": codec([OXI, "-q", "-o", "max", "--strip", "all", "--out", "{c}", "{i}"], None, "PNG, oxipng -o max", inp="png", cext=".png"),
    "qoi": codec(["ffmpeg", "-v", "error", "-y", "-i", "{i}", "-c:v", "qoi", "-f", "image2", "{c}"], ["ffmpeg", "-v", "error", "-y", "-i", "{c}", "{d}"], "QOI", cext=".qoi", dext=".png"),
    "xz": codec(["xz", "-9e", "-k", "-c", "{i}"], ["xz", "-d", "-c", "{c}"], "xz -9e on raw PNM", stdout=True),
    "zstd": codec(["zstd", "-q", "--ultra", "-22", "-c", "{i}"], ["zstd", "-q", "-d", "-c", "{c}"], "zstd --ultra -22", stdout=True),
    "bzip2": codec(["bzip2", "-9", "-k", "-c", "{i}"], ["bzip2", "-d", "-c", "{c}"], "bzip2 -9", stdout=True),
}


def sha16(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def pixels(path):
    image = Image.open(path)
    if image.mode not in ("L", "RGB"):
        image = image.convert("RGB" if len(image.getbands()) > 1 else "L")
    return np.asarray(image)


def same_image(decoded, original):
    if decoded.ndim == 3 and original.ndim == 2:  # some decoders write grey as RGB
        if not (np.array_equal(decoded[..., 0], decoded[..., 1]) and np.array_equal(decoded[..., 0], decoded[..., 2])):
            return False
        decoded = decoded[..., 0]
    return decoded.shape == original.shape and np.array_equal(decoded, original)


def call(argv, out_path=None):
    t0 = time.perf_counter()
    if out_path is None:
        r = subprocess.run(argv, capture_output=True)
    else:
        with open(out_path, "wb") as fh:
            r = subprocess.run(argv, stdout=fh, stderr=subprocess.PIPE)
    return r, time.perf_counter() - t0


def run_one(name, src):
    """Encode, decode and compare one file. Failures are cached too, with the reason."""
    cfg = CODECS[name]
    cached = CACHE / f"{name}-{sha16(src)}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    work = WORK / name
    work.mkdir(parents=True, exist_ok=True)
    inp = src
    if cfg["inp"] == "png":
        inp = work / f"{src.stem}_{src.suffix[1:]}.png"
        Image.open(src).save(inp)
    comp = work / f"{src.name}.cmp{cfg['cext']}"
    dec = work / f"{src.name}.dec{cfg['dext'] or src.suffix}"
    for f in (comp, dec):
        f.unlink(missing_ok=True)
    fill = lambda argv: [str(a).format(i=inp, c=comp, d=dec) for a in argv]

    def save(result):
        cached.write_text(json.dumps(result))
        for f in (comp, dec):
            f.unlink(missing_ok=True)
        return result

    r, enc = call(fill(cfg["enc"]), comp if cfg["stdout"] else None)
    if r.returncode != 0 or not comp.exists() or comp.stat().st_size == 0:
        return save({"error": f"encoder exit {r.returncode}: {(r.stderr or b'')[-300:]!r}"})
    size = comp.stat().st_size
    if cfg["dec"] is None:
        t0 = time.perf_counter()
        out = pixels(comp)
        dec_time = time.perf_counter() - t0
    else:
        r, dec_time = call(fill(cfg["dec"]), dec if cfg["stdout"] else None)
        if r.returncode != 0 or not dec.exists():
            return save({"bytes": size, "enc": enc, "error": f"decoder exit {r.returncode}: {(r.stderr or b'')[-300:]!r}"})
        try:
            out = pixels(dec)
        except Exception as e:  # noqa: BLE001 - a decoder that writes garbage is a result, not a crash
            return save({"bytes": size, "enc": enc, "error": f"decoded file unreadable: {e}"})
    return save({"bytes": size, "enc": enc, "dec": dec_time, "exact": bool(same_image(out, pixels(src)))})


def dev_files():
    return sorted(DEV.glob("*.pgm")) + sorted(DEV.glob("*.ppm"))


def applies(name, path):
    only = CODECS[name]["only"]
    return only is None or path.suffix == only


def cmd_run(names):
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in names or list(CODECS):
        for path in dev_files():
            if applies(name, path):
                print(name, path.name, run_one(name, path), flush=True)


def cmd_setup():
    """Fetch every rival into $TRUEPIX_BENCH/tools. JPEG 2000, QOI, xz, zstd and bzip2 come from the system."""
    (T / "dl").mkdir(parents=True, exist_ok=True)
    for folder, url in DOWNLOADS.items():
        if (T / folder).exists():
            continue
        archive = T / "dl" / url.rsplit("/", 1)[1]
        print("downloading", url)
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(T / folder)
    if not ICB.exists():
        print("cloning", ICB_GIT, "(codec/ only)")
        bench.sh("git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", ICB_GIT, T / "icb")
        bench.sh("git", "sparse-checkout", "set", "--no-cone", "/codec/*", cwd=T / "icb")
    missing = [tool for tool in ("opj_compress", "ffmpeg", "xz", "zstd", "bzip2") if not shutil.which(tool)]
    if missing:
        print("not on PATH, those codecs will fail:", ", ".join(missing))


# bench.py measures these; their cache keys are name-version-filehash.
BENCH_CODECS = {"truepix": "Truepix", "paq8px-8": "paq8px v218 -8", "paq8px-8L": "paq8px v218 -8L (LSTM)"}
GROUPS = {"grey": (".pgm", 1), "colour": (".ppm", 3)}


def bench_result(name, path, truepix_key):
    key = f"truepix-{truepix_key}" if name == "truepix" else f"{name}-{bench.tool_version(name)}"
    f = bench.CACHE / f"{key}-{sha16(path)}.json"
    return json.loads(f.read_text()) if f.exists() else None


def result(name, path, truepix_key):
    if name in BENCH_CODECS:
        return bench_result(name, path, truepix_key)
    f = CACHE / f"{name}-{sha16(path)}.json"
    return json.loads(f.read_text()) if f.exists() else None


def summarise(truepix_key):
    """Totals per group for every codec with a complete set; per-file sizes kept for the charts."""
    out = {"set": "dev", "truepix": truepix_key, "groups": {}}
    for group, (suffix, samples) in GROUPS.items():
        files = [p for p in dev_files() if p.suffix == suffix]
        megapixels = sum(Image.open(p).size[0] * Image.open(p).size[1] for p in files) / 1e6
        rows = {}
        for name in list(BENCH_CODECS) + list(CODECS):
            if name in CODECS and not applies(name, files[0]):
                continue
            rs = [result(name, p, truepix_key) for p in files]
            if any(r is None or "error" in r for r in rs):
                continue
            exact = [r.get("exact") for r in rs]
            rows[name] = {
                "label": BENCH_CODECS.get(name) or CODECS[name]["note"],
                "bytes": sum(r["bytes"] for r in rs),
                "bpsp": sum(r["bytes"] for r in rs) * 8 / (megapixels * 1e6 * samples),
                "enc_s_per_mp": sum(r["enc"] for r in rs) / megapixels,
                "dec_s_per_mp": None if any(r.get("dec") is None for r in rs) else sum(r["dec"] for r in rs) / megapixels,
                "checked": None not in exact,
                "wrong": sum(1 for e in exact if e is False),
                "files": {p.stem: r["bytes"] for p, r in zip(files, rs)},
            }
        out["groups"][group] = {"files": len(files), "megapixels": megapixels,
                                "codecs": dict(sorted(rows.items(), key=lambda kv: kv[1]["bytes"]))}
    return out


def cmd_export(truepix_key, path):
    data = summarise(truepix_key)
    text = json.dumps(data, indent=1)
    if path:
        Path(path).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def seconds(x):
    return "n/a" if x is None else f"{x:,.0f}" if x >= 10 else f"{x:.2f}"


def markdown(data):
    lines = []
    for group, g in data["groups"].items():
        base = g["codecs"]["truepix"]["bytes"]
        lines += [f"### {group.capitalize()}: {g['files']} crops, {g['megapixels']:.2f} MP", "",
                  "| # | Codec | Bytes | bpsp | vs Truepix | Encode s/MP | Decode s/MP | Exact |",
                  "|---|---|---|---|---|---|---|---|"]
        for rank, (name, c) in enumerate(g["codecs"].items(), 1):
            vs = "" if name == "truepix" else f"{(c['bytes'] / base - 1) * 100:+.2f}%"
            exact = "not checked" if not c["checked"] else "yes" if not c["wrong"] else f"**no, {c['wrong']} wrong**"
            label = f"**{c['label']}**" if name == "truepix" else c["label"]
            lines.append(f"| {rank} | {label} | {c['bytes']:,} | {c['bpsp']:.3f} | {vs} | "
                         f"{seconds(c['enc_s_per_mp'])} | {seconds(c['dec_s_per_mp'])} | {exact} |")
        lines.append("")
    return "\n".join(lines)


def latex(data):
    """One row per codec, grey and colour side by side, ordered by colour size (grey-only last)."""
    grey, colour = data["groups"]["grey"]["codecs"], data["groups"]["colour"]["codecs"]
    names = list(colour) + [n for n in grey if n not in colour]
    tex = lambda s: s.replace("_", r"\_").replace("-", "-{}").replace("~", r"\textasciitilde{}")

    def cells(group, name):
        c = group.get(name)
        if c is None:
            return "--", "--"
        if c["wrong"]:
            return f"({c['bpsp']:.3f})", r"\textit{wrong}"
        base = group["truepix"]["bytes"]
        return f"{c['bpsp']:.3f}", ("--" if name == "truepix" else f"+{(c['bytes'] / base - 1) * 100:.2f}")

    rows = []
    for name in names:
        label = "Truepix (current build)" if name == "truepix" else (colour.get(name) or grey[name])["label"]
        g, c = cells(grey, name), cells(colour, name)
        enc = colour.get(name, grey.get(name))["enc_s_per_mp"]
        row = f"{tex(label)} & {g[0]} & {g[1]} & {c[0]} & {c[1]} & {enc:,.0f}".replace(",", "{,}") if enc >= 10 else \
              f"{tex(label)} & {g[0]} & {g[1]} & {c[0]} & {c[1]} & {enc:.2f}"
        rows.append((r"\textbf{" + row.replace(" & ", r"} & \textbf{") + "}" if name == "truepix" else row) + r"\\")
    head = [r"% Generated by benchmarks/codecs.py latex from benchmarks/results/codecs-dev.json: do not edit.",
            r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
            r"& \multicolumn{2}{c}{Grey} & \multicolumn{2}{c}{Colour} &\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"Codec & bpp & vs TP (\%) & bpsp & vs TP (\%) & Enc.\ s/MP\\", r"\midrule"]
    return "\n".join(head + rows + [r"\bottomrule", r"\end{tabular}", ""])


def cmd_latex(path, out):
    text = latex(json.loads(Path(path).read_text(encoding="utf-8")))
    if out:
        Path(out).write_text(text, encoding="utf-8")
    else:
        print(text)


def cmd_table(path):
    print(markdown(json.loads(Path(path).read_text(encoding="utf-8"))))


def cmd_list():
    for name, cfg in CODECS.items():
        print(f"{name:8} {cfg['note']}\n         {' '.join(str(a) for a in cfg['enc'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup", "run", "list", "export", "table", "latex"])
    ap.add_argument("--truepix", help="16-hex-digit hash of the Truepix build whose cached results to use")
    ap.add_argument("--out", help="write the export here instead of printing it")
    ap.add_argument("codecs", nargs="*")
    a = ap.parse_args()
    unknown = [n for n in a.codecs if n not in CODECS] if a.cmd == "run" else []
    if unknown:
        ap.error(f"unknown codecs: {unknown}; see 'list'")
    if a.cmd == "latex":
        return cmd_latex(a.codecs[0] if a.codecs else Path(__file__).parent / "results" / "codecs-dev.json", a.out)
    if a.cmd == "table":
        return cmd_table(a.codecs[0] if a.codecs else Path(__file__).parent / "results" / "codecs-dev.json")
    if a.cmd == "export" and not a.truepix:
        a.truepix = bench.sha(bench.CORE)[:16] if bench.CORE.exists() else ap.error("--truepix is needed: no built codec")
    {"setup": cmd_setup, "run": lambda: cmd_run(a.codecs), "list": cmd_list,
     "export": lambda: cmd_export(a.truepix, a.out)}[a.cmd]()


if __name__ == "__main__":
    main()
