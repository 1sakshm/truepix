"""Bundle the hybrid paper's source for arXiv and prove the bundle builds on its own.

    uv run python paper/hybrid/make_arxiv.py   ->  paper/hybrid/arxiv/truepix-arxiv.tar.gz

arXiv runs pdflatex itself and does not run BibTeX, so the bundle carries paper.bbl. Full-line
comments are dropped from the copies (arXiv publishes the source). The bundle is then compiled
in an empty temporary folder with nothing but its own files.
"""
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "arxiv"
TEX = ["paper.tex", "numbers.tex", "codecs.tex", "devlog.tex", *sorted(p.name for p in HERE.glob("fig-*.tex"))]
OTHER = ["truepix.sty", "paper.bbl"]


def strip_comments(text):
    return "".join(line for line in text.splitlines(keepends=True) if not re.match(r"^\s*%", line))


def main():
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "paper.tex"], cwd=HERE, check=True,
                   capture_output=True)
    src = OUT / "src"
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir(parents=True)
    for name in TEX:
        (src / name).write_text(strip_comments((HERE / name).read_text(encoding="utf-8")), encoding="utf-8")
    for name in OTHER:
        shutil.copy(HERE / name, src / name)
    if "pending" in (src / "numbers.tex").read_text(encoding="utf-8") and "--allow-pending" not in sys.argv:
        print("warning: numbers.tex still has [pending] values")

    with tempfile.TemporaryDirectory(dir=OUT) as t:
        for f in src.iterdir():
            shutil.copy(f, t)
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], cwd=t,
                               capture_output=True, text=True, errors="replace")
            if r.returncode:
                sys.exit("bundle does not build:\n" + r.stdout[-3000:])
        log = (Path(t) / "paper.log").read_text(errors="replace")
        bad = [l for l in log.splitlines() if "undefined" in l.lower() and ("Reference" in l or "Citation" in l)]
        if bad:
            sys.exit("undefined references in the bundle:\n" + "\n".join(bad[:10]))
        pages = re.search(r"Output written on paper\.pdf \((\d+) pages", log)
        shutil.copy(Path(t) / "paper.pdf", OUT / "truepix-arxiv-preview.pdf")

    tar = OUT / "truepix-arxiv.tar.gz"
    with tarfile.open(tar, "w:gz") as z:
        for f in sorted(src.iterdir()):
            z.add(f, arcname=f.name)
    print(f"{tar} ({tar.stat().st_size // 1024} KB, {len(list(src.iterdir()))} files, "
          f"{pages.group(1) if pages else '?'} pages); preview: {OUT / 'truepix-arxiv-preview.pdf'}")


if __name__ == "__main__":
    main()
