"""Fast size check for experiments: encode only, totals per group, no decoding.

    python benchmarks/quick.py EXE [--set dev] [--n 16] [--jobs 8] [--grey] [--colour] [--tag NAME]

Prints total bytes for grey (.pgm) and colour (.ppm) crops and appends a line to
$TRUEPIX_BENCH/quick.jsonl. Use bench.py (with decoding) before trusting a result.
"""
import argparse, json, os, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path(os.environ.get("TRUEPIX_BENCH", Path.home() / "truepix-bench"))

def size(exe, path, env):
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "a.tpix"
        subprocess.run([exe, "c", str(path), str(out)], check=True, capture_output=True, env=env)
        return out.stat().st_size

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exe")
    ap.add_argument("--set", default="dev")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--grey", action="store_true")
    ap.add_argument("--colour", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    folder = HOME / "images" / a.set
    kinds = [k for k, on in (("pgm", a.grey), ("ppm", a.colour)) if on] or ["pgm", "ppm"]
    paths = [p for k in kinds for p in sorted(folder.glob(f"*.{k}"))[:a.n]]
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as pool:
        sizes = list(pool.map(lambda p: size(a.exe, p, dict(os.environ)), paths))
    per = {p.name: s for p, s in zip(paths, sizes)}
    res = {"tag": a.tag, "exe": a.exe, "set": a.set, "n": a.n, "time": time.strftime("%H:%M"), "secs": round(time.time() - t0)}
    for k, g in (("pgm", "grey"), ("ppm", "colour")):
        if k in kinds:
            res[g] = sum(s for n, s in per.items() if n.endswith(k))
    res["files"] = per
    print(json.dumps({k: v for k, v in res.items() if k != "files"}))
    with (HOME / "quick.jsonl").open("a") as f:
        f.write(json.dumps(res) + "\n")

if __name__ == "__main__":
    main()
