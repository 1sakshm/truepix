"""Draw the dev comparison as one image: both tables side by side, rendered by headless Chrome.

    uv run python benchmarks/codec_figure.py [results/codecs-dev.json] [out.png]
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROMES = [shutil.which("chrome"), shutil.which("google-chrome"), shutil.which("chromium"),
           r"C:/Program Files/Google/Chrome/Application/chrome.exe",
           r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"]

SHORT = {
    "truepix": "Truepix", "paq8px-8": "paq8px v218 -8", "paq8px-8L": "paq8px v218 -8L (LSTM)",
    "gralic": "GraLIC 1.11", "bmf": "BMF 2.01", "bmf-s": "BMF 2.01 -s", "lea": "LEA 0.6b", "emma": "EMMA",
    "nbli": "NBLI 0.4 -ga", "halic": "HALIC 0.7.2", "qlic2": "QLIC2", "flic": "FLIC 2.1", "bim": "BIM 0.3",
    "mrp": "MRP 0.5", "jxl-e7": "JPEG XL 0.13 (default)", "jxl-e9": "JPEG XL 0.13 -e 9",
    "jxl-e10": "JPEG XL 0.13 -e 10", "webp": "WebP 1.6 lossless -z 9", "avif": "AVIF 1.4.2 lossless -s 0",
    "jp2": "JPEG 2000 (OpenJPEG)", "jpegls": "JPEG-LS", "png": "PNG (oxipng -o max)", "qoi": "QOI",
    "xz": "xz -9e", "zstd": "zstd --ultra -22", "bzip2": "bzip2 -9",
}
KIND = {"truepix": "ours", "paq8px-8": "cm", "paq8px-8L": "cm", "gralic": "img", "bmf": "img", "bmf-s": "img",
        "lea": "img", "emma": "img", "nbli": "img", "halic": "img", "qlic2": "img", "flic": "img", "bim": "img",
        "mrp": "img", "jxl-e7": "std", "jxl-e9": "std", "jxl-e10": "std", "webp": "std", "avif": "std",
        "jp2": "std", "jpegls": "std", "png": "std", "qoi": "std", "xz": "gen", "zstd": "gen", "bzip2": "gen"}

def rows_for(g):
    rows = []
    for n, c in g["codecs"].items():
        exact = "unk" if not c["checked"] else "ok" if not c["wrong"] else f"{c['wrong']}/{g['files']} wrong"
        rows.append(dict(n=n, bytes=c["bytes"], bpsp=c["bpsp"], enc=c["enc_s_per_mp"], dec=c["dec_s_per_mp"], exact=exact))
    return rows


def t(x):
    if x is None:
        return '<span class="dim">≈ enc</span>'
    return f"{x:,.0f}" if x >= 10 else f"{x:.2f}"


def table(title, sub, g):
    rows = rows_for(g)
    partial = []
    base = next(r["bytes"] for r in rows if r["n"] == "truepix")
    worst = max(r["bytes"] / base - 1 for r in rows)
    h = [f'<section><h2>{title}</h2><p class="sub">{sub}</p><table><thead><tr><th>#</th><th class="l">Codec</th>'
         '<th>Bytes</th><th>bpsp</th><th class="l bar">vs Truepix</th><th>Encode<br>s/MP</th><th>Decode<br>s/MP</th><th>Exact</th></tr></thead><tbody>']
    for i, r in enumerate(rows, 1):
        d = r["bytes"] / base - 1
        w = 0 if r["n"] == "truepix" else max(1.5, 100 * (d / worst) ** 0.5)
        lab = "—" if r["n"] == "truepix" else f"+{d * 100:.2f}%"
        ex = {"ok": '<span class="ok">✓</span>', "unk": '<span class="dim">not checked</span>'}.get(
            r["exact"], f'<span class="bad">✗ {r["exact"]}</span>')
        h.append(f'<tr class="{KIND[r["n"]]}"><td class="rk">{i}</td><td class="l nm"><i class="dot"></i>{SHORT[r["n"]]}</td>'
                 f'<td>{r["bytes"]:,}</td><td>{r["bpsp"]:.3f}</td>'
                 f'<td class="l bar"><div class="trk"><div class="fill" style="width:{w:.1f}%"></div></div><span>{lab}</span></td>'
                 f'<td>{t(r["enc"])}</td><td>{t(r["dec"])}</td><td>{ex}</td></tr>')
    h.append("</tbody></table>")
    if partial:
        pass
    h.append("</section>")
    return "".join(h)


CSS = """
*{box-sizing:border-box}body{margin:0;background:#f6f5f2;font:14px/1.35 "Segoe UI",system-ui,sans-serif;color:#1d1d1f}
.wrap{width:1880px;padding:40px 44px 32px}
h1{font-size:30px;margin:0 0 6px;letter-spacing:-.01em}.lede{margin:0 0 26px;color:#55555a;font-size:15px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:28px;align-items:start}
section{background:#fff;border:1px solid #e4e2dc;border-radius:12px;padding:20px 20px 14px}
h2{margin:0;font-size:19px}.sub{margin:2px 0 12px;color:#6b6b70;font-size:13px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th{font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;color:#6b6b70;font-weight:600;text-align:right;padding:6px 8px;border-bottom:1px solid #e4e2dc;vertical-align:bottom}
td{text-align:right;padding:5px 8px;border-bottom:1px solid #f0eee9;white-space:nowrap}
.l{text-align:left}.rk{color:#9a9a9f;width:22px}.nm{font-weight:500}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:8px;vertical-align:1px;background:#b9b7b0}
tr.ours td{background:#eef4ff;font-weight:700}tr.ours .dot{background:#2563eb}
tr.cm .dot{background:#7c3aed}tr.img .dot{background:#0d9488}tr.std .dot{background:#d97706}tr.gen .dot{background:#9a9a9f}
.bar{width:210px}.trk{display:inline-block;width:120px;height:8px;background:#f0eee9;border-radius:4px;vertical-align:middle;margin-right:8px;overflow:hidden}
.fill{height:100%;background:#c9c6be;border-radius:4px}tr.cm .fill{background:#a78bfa}
.ok{color:#15803d;font-weight:700}.bad{color:#b91c1c;font-weight:700}.dim{color:#9a9a9f;font-weight:400}
.pend{margin:10px 2px 0;color:#6b6b70;font-size:12.5px}
.legend{display:flex;gap:22px;margin:22px 2px 10px;color:#55555a;font-size:13px}.legend span{display:flex;align-items:center}
.notes{color:#6b6b70;font-size:12.5px;margin:0 2px;columns:2;column-gap:40px}.notes p{margin:0 0 5px;break-inside:avoid}
"""


def page(data):
    g = data["groups"]
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body><div class="wrap">
<h1>Lossless image compression: Truepix vs other codecs</h1>
<p class="lede">32 DIV2K photo crops (800×600, DIV2K 0825–0840; grey = green channel), all on one laptop
(AMD Ryzen 7 5800HS). Sorted by total size, smallest first. <b>bpsp</b> = bits per sample. Time = wall-clock seconds per megapixel (one crop = 0.48 MP).</p>
<div class="grid">{table("Greyscale", "16 crops, 8-bit", g["grey"])}{table("Colour", "16 crops, 24-bit RGB", g["colour"])}</div>
<div class="legend"><span><i class="dot" style="background:#2563eb"></i>Truepix</span><span><i class="dot" style="background:#7c3aed"></i>Context-mixing archiver</span>
<span><i class="dot" style="background:#0d9488"></i>Specialist image codecs</span><span><i class="dot" style="background:#d97706"></i>Standard formats</span>
<span><i class="dot" style="background:#9a9a9f"></i>General-purpose compressors</span></div>
<div class="notes">
<p><b>Exact</b>: decoded and compared pixel for pixel. paq8px -8L was only encoded. paq8px -8 was timed on the idle laptop, most others while other jobs ran.</p>
<p>GraLIC's greyscale decoder outputs wrong pixels on 5 of 16 crops (its colour mode is exact).</p>
<p>Truepix uses up to 3 threads for colour; JPEG XL and AVIF use several threads by default; most others use one.</p>
<p>Truepix was tuned on these crops; validation on unseen photos is still to come.</p>
<p>Not run: cmix (needs about 24 GB of RAM) and paq8px -9L (4.2 GB). Truepix build {data["truepix"][:8]}.</p>
</div></div></body></html>"""


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "codecs-dev.json"
    png = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".png")
    html = png.with_suffix(".html")
    html.write_text(page(json.loads(src.read_text(encoding="utf-8"))), encoding="utf-8")
    chrome = next(c for c in CHROMES if c and os.path.exists(c))
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--screenshot={png.resolve()}", "--window-size=1880,1215", html.resolve().as_uri()],
                   capture_output=True, timeout=120, check=True)
    html.unlink()
    print(png)


if __name__ == "__main__":
    main()
