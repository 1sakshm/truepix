"""Reproducible Linux benchmark for Truepix against JPEG XL and paq8px.

    uv run python benchmarks/bench.py setup            # download images and rival tools, build Truepix
    uv run python benchmarks/bench.py run dev          # Truepix on the tuning crops (fast loop)
    uv run python benchmarks/bench.py run dev --rivals # also JPEG XL e9/e10 and paq8px (cached)
    uv run python benchmarks/bench.py run val --rivals # full images, Set A (DIV2K 0801-0824)
    uv run python benchmarks/bench.py run dev --only paq8px-8L --jobs 1   # one rival, one file at a time
    uv run python benchmarks/bench.py lock             # checksum the locked set without opening it

Everything lives under $TRUEPIX_BENCH (default ~/truepix-bench). Rival results are cached by
tool version and file hash, so only Truepix is re-run after a code change.

Sets
  dev   16 colour + 16 grey crops of DIV2K 0825-0840, 800x600 from the centre. Grey is the green
        channel. Same source images as the paper's tuning crops; the crop rule is new.
  val   DIV2K 0801-0824, full size (the paper's Set A, already seen). For checking that a gain
        on crops holds on whole photos. Never tune on it directly.
  lock  DIV2K 0889-0900, never opened. Scored once, by a frozen build, at the end.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("TRUEPIX_BENCH", Path.home() / "truepix-bench"))
IMAGES, TOOLS, CACHE = HOME / "images", HOME / "tools", HOME / "cache"
EXE = ".exe" if os.name == "nt" else ""
CORE = Path(os.environ.get("TRUEPIX_CORE", ROOT / f"truepix-core{EXE}"))
CJXL = TOOLS / "jxl" / "tools" / "cjxl"
DJXL = TOOLS / "jxl" / "tools" / "djxl"
PAQ = TOOLS / "paq8px" / "b" / f"paq8px{EXE}"
CMIX = TOOLS / "cmix" / f"cmix{EXE}"
DIV2K_URL = "https://huggingface.co/datasets/deepinv/DIV2K/resolve/main/DIV2K_valid_HR.zip"
JXL_URL = "https://github.com/libjxl/libjxl/releases/download/v0.11.1/jxl-linux-x86_64-static-v0.11.1.tar.gz"
PAQ_GIT = "https://github.com/hxim/paq8px"
SETS = {"dev": range(825, 841), "val": range(801, 825), "lock": range(889, 901)}


def sh(*cmd, **kw):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, **kw)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup():
    for d in (IMAGES, TOOLS, CACHE):
        d.mkdir(parents=True, exist_ok=True)
    full = IMAGES / "full"
    if not full.exists():
        zpath = TOOLS / "div2k_valid.zip"
        if not zpath.exists():
            print("downloading DIV2K validation (450 MB)")
            sh("curl", "-sSL", "-o", zpath, DIV2K_URL)
        full.mkdir()
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                stem = Path(name).stem
                if name.endswith(".png") and stem.isdigit() and int(stem) not in SETS["lock"]:
                    (full / f"{stem}.png").write_bytes(z.read(name))
                elif name.endswith(".png") and stem.isdigit():
                    locked = IMAGES / "lock"
                    locked.mkdir(exist_ok=True)
                    (locked / f"{stem}.png").write_bytes(z.read(name))  # stored, never decoded here
    make_sets()
    if not CJXL.exists():
        (TOOLS / "jxl").mkdir(exist_ok=True)
        sh("curl", "-sSL", "-o", TOOLS / "jxl.tgz", JXL_URL)
        sh("tar", "xzf", TOOLS / "jxl.tgz", "-C", TOOLS / "jxl")
    if not PAQ.exists():
        sh("git", "clone", "--depth", "1", PAQ_GIT, TOOLS / "paq8px")
        (TOOLS / "paq8px" / "b").mkdir(exist_ok=True)
        sh("cmake", "..", "-DCMAKE_BUILD_TYPE=Release", "-DNATIVECPU=ON", cwd=TOOLS / "paq8px" / "b")
        sh("make", f"-j{os.cpu_count()}", cwd=TOOLS / "paq8px" / "b")
    build()
    print("ready:", HOME)


def make_sets():
    dev = IMAGES / "dev"
    if not dev.exists():
        dev.mkdir()
        for n in SETS["dev"]:
            a = np.asarray(Image.open(IMAGES / "full" / f"{n:04d}.png").convert("RGB"))
            h, w = a.shape[:2]
            y, x = (h - 600) // 2, (w - 800) // 2
            crop = a[y:y + 600, x:x + 800]
            Image.fromarray(crop).save(dev / f"{n:04d}.ppm")
            Image.fromarray(np.ascontiguousarray(crop[:, :, 1])).save(dev / f"{n:04d}.pgm")
    val = IMAGES / "val"
    if not val.exists():
        val.mkdir()
        for n in SETS["val"]:
            Image.open(IMAGES / "full" / f"{n:04d}.png").convert("RGB").save(val / f"{n:04d}.ppm")


def build(out=CORE):
    flags = ["-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-pthread"]
    sh("g++", *flags, ROOT / "truepix-core.cpp", "-o", out)


def tool_version(name):
    if name.startswith("jxl"):
        return sh(CJXL, "--version").stdout.decode().split()[1]
    if name.startswith("paq8px"):
        return git_rev(TOOLS / "paq8px")  # the exact commit that was built
    if name == "cmix":
        return git_rev(TOOLS / "cmix")
    return "png"


def git_rev(d):
    return sh("git", "-C", d, "rev-parse", "--short=10", "HEAD").stdout.decode().strip()


def run_cmix(path):
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "a.cmix"
        t0 = time.perf_counter()
        sh(CMIX, "-c", path, out)
        enc = time.perf_counter() - t0
        return {"bytes": out.stat().st_size, "enc": enc, "dec": None, "exact": None}


def run_truepix(path):
    with tempfile.TemporaryDirectory() as t:
        packed, back = Path(t) / "a.tpix", Path(t) / ("b" + path.suffix)
        t0 = time.perf_counter()
        sh(CORE, "c", path, packed, *os.environ.get("TRUEPIX_ARGS", "").split())
        enc = time.perf_counter() - t0
        t0 = time.perf_counter()
        sh(CORE, "d", packed, back)
        dec = time.perf_counter() - t0
        exact = np.array_equal(np.asarray(Image.open(back)), np.asarray(Image.open(path)))
        return {"bytes": packed.stat().st_size, "enc": enc, "dec": dec, "exact": exact}


def run_jxl(path, effort):
    with tempfile.TemporaryDirectory() as t:
        out, back = Path(t) / "a.jxl", Path(t) / "b.png"
        t0 = time.perf_counter()
        sh(CJXL, path, out, "-d", "0", "-e", effort, "--quiet", *(["--allow_expert_options"] if effort > 9 else []))
        enc = time.perf_counter() - t0
        t0 = time.perf_counter()
        sh(DJXL, out, back, "--quiet")
        dec = time.perf_counter() - t0
        exact = np.array_equal(np.asarray(Image.open(back)), np.asarray(Image.open(path)))
        return {"bytes": out.stat().st_size, "enc": enc, "dec": dec, "exact": exact}


VERIFY_PAQ = False  # --verify-paq: also decode, which doubles the time


def run_paq(path, level="-8"):
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / ("in" + path.suffix)
        shutil.copy(path, src)
        t0 = time.perf_counter()
        sh(PAQ, level, src, Path(t) / "a", cwd=t)
        enc = time.perf_counter() - t0
        packed = next(Path(t).glob("a*"))
        if not VERIFY_PAQ:
            return {"bytes": packed.stat().st_size, "enc": enc, "dec": None, "exact": None}  # symmetric; decode ~= encode
        back = Path(t) / ("back" + path.suffix)
        t0 = time.perf_counter()
        sh(PAQ, "-d", packed, back, cwd=t)
        dec = time.perf_counter() - t0
        exact = back.exists() and back.read_bytes() == path.read_bytes()
        return {"bytes": packed.stat().st_size, "enc": enc, "dec": dec, "exact": exact}


RIVALS = {"jxl-e9": lambda p: run_jxl(p, 9), "jxl-e10": lambda p: run_jxl(p, 10), "paq8px-8": run_paq,
          "paq8px-8L": lambda p: run_paq(p, "-8L"),
          "paq8px-9L": lambda p: run_paq(p, "-9L"), "cmix": run_cmix}


def truepix_cached(path):
    """Truepix results are cached by codec and file hash, so an interrupted run resumes where it stopped."""
    key = f"truepix-{sha(CORE)[:16]}-{sha(path)[:16]}"
    f = CACHE / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    r = run_truepix(path)
    if r["exact"]:
        f.write_text(json.dumps(r))
    return r


def cached(name, path):
    key = f"{name}-{tool_version(name)}-{sha(path)[:16]}"
    f = CACHE / f"{key}.json"
    if f.exists():
        r = json.loads(f.read_text())
        if not (VERIFY_PAQ and name.startswith("paq8px") and r["exact"] is None):
            return r
    r = RIVALS[name](path)
    if r["bytes"] < 1000:  # a failed run (killed, out of memory) leaves a stub; never cache it
        raise RuntimeError(f"{name} wrote only {r['bytes']} bytes for {path.name}")
    f.write_text(json.dumps(r))
    return r


def run(which, rivals, jobs, skip, only=()):
    folder = IMAGES / which
    paths = sorted(folder.glob("*.pgm")) + sorted(folder.glob("*.ppm"))
    names = ["truepix"] + ([n for n in RIVALS if n not in skip and (not only or n in only)] if rivals or only else [])
    rows = {p: {} for p in paths}
    tasks = [(n, p) for n in names for p in paths]

    def go(task):
        n, p = task
        rows[p][n] = truepix_cached(p) if n == "truepix" else cached(n, p)

    # Truepix tiles large images over threads itself; keep its own jobs low on full images.
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(go, tasks))
    report(which, paths, rows, names)


def report(which, paths, rows, names):
    groups = {"grey": [p for p in paths if p.suffix == ".pgm"], "colour": [p for p in paths if p.suffix == ".ppm"]}
    out = {"set": which, "core_sha": sha(CORE)[:12], "time": time.strftime("%Y-%m-%d %H:%M"), "groups": {}}
    for g, ps in groups.items():
        if not ps:
            continue
        px = sum(Image.open(p).size[0] * Image.open(p).size[1] for p in ps)
        base = sum(rows[p]["truepix"]["bytes"] for p in ps)
        print(f"\n{which} {g}: {len(ps)} images, {px / 1e6:.2f} MP")
        print(f"  {'codec':10} {'bytes':>12} {'bpp':>7} {'vs truepix':>11} {'tp wins':>8} {'enc s/MP':>9} {'dec s/MP':>9} exact")
        out["groups"][g] = {}
        for n in names:
            tot = sum(rows[p][n]["bytes"] for p in ps)
            enc = sum(rows[p][n]["enc"] for p in ps) / (px / 1e6)
            decs = [rows[p][n]["dec"] for p in ps]
            dec = sum(decs) / (px / 1e6) if None not in decs else float("nan")
            wins = sum(rows[p]["truepix"]["bytes"] < rows[p][n]["bytes"] for p in ps)
            ex = {rows[p][n]["exact"] for p in ps}
            exact = "yes" if ex == {True} else ("n/a" if ex == {None} else "NO")
            print(f"  {n:10} {tot:>12,} {tot * 8 / px:7.3f} {tot / base - 1:+10.2%} {wins:>5}/{len(ps):<2} {enc:9.2f} {dec:9.2f} {exact}")
            out["groups"][g][n] = {"bytes": tot, "bpp": tot * 8 / px, "enc_s_per_mp": enc, "dec_s_per_mp": dec, "exact": exact}
        if any(rows[p]["truepix"]["exact"] is False for p in ps):
            print("  !! TRUEPIX ROUND TRIP FAILED:", [p.name for p in ps if not rows[p]["truepix"]["exact"]])
    log = HOME / "results.jsonl"
    with log.open("a") as f:
        f.write(json.dumps(out) + "\n")


def lock():
    for p in sorted((IMAGES / "lock").glob("*.png")):
        print(sha(p), p.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "build", "run", "lock"])
    ap.add_argument("set", nargs="?", default="dev", choices=["dev", "val"])
    ap.add_argument("--rivals", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=[], choices=list(RIVALS), help="run just these rivals (implies --rivals)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--verify-paq", action="store_true", help="decode paq8px's output too and compare it byte for byte")
    a = ap.parse_args()
    VERIFY_PAQ = a.verify_paq
    {"setup": setup, "build": build, "lock": lock}.get(a.cmd, lambda: run(a.set, a.rivals, a.jobs, set(a.skip), set(a.only)))()
