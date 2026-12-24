"""Build the Truepix website from the paper's data, so its charts match the results."""

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent
PAPER = HERE.parent / "paper"
DEV = json.loads((HERE.parent / "benchmarks" / "results" / "codecs-dev.json").read_text(encoding="utf-8"))

# Truepix Max on the dev crops: the rows the site shows, in the names it uses.
SHORT = {
    "truepix": "Truepix Max", "paq8px-8L": "paq8px -8L", "paq8px-8": "paq8px -8", "bmf-s": "BMF -s",
    "mrp": "MRP", "emma": "EMMA", "gralic": "GraLIC", "jxl-e10": "JPEG XL e10", "webp": "WebP lossless",
    "png": "PNG (oxipng)",
}
MAX_ROWS = {
    "grey": ["truepix", "paq8px-8L", "paq8px-8", "bmf-s", "mrp", "jxl-e10", "webp", "png"],  # GraLIC's grey decode is wrong
    "colour": ["truepix", "paq8px-8L", "paq8px-8", "bmf-s", "emma", "gralic", "jxl-e10", "webp", "png"],
}

# Set C, the final test: bits per pixel and how much larger each rival's total was.
METHODS = [
    ("Truepix", 8.110, None),
    ("JPEG XL, effort 10", 8.404, 3.62),
    ("JPEG XL, effort 9", 8.596, 5.99),
    ("FLIF", 8.863, 9.28),
    ("WebP lossless", 9.447, 16.48),
    ("PNG as distributed", 12.832, 58.22),
]
SPEED = [
    ("Truepix", "12.0", "smallest"),
    ("JPEG XL, effort 10", "42.0", "+3.71%"),
    ("JPEG XL, effort 9", "1.8", "+6.17%"),
    ("FLIF", "14.3", "+10.62%"),
    ("WebP lossless", "10.0", "+20.27%"),
]
BUILDS = ["GCC AVX2", "GCC FMA", "GCC SSE2", "GCC -O0", "Clang x64", "Clang x86", "WebAssembly"]
IMAGES = ["Plain RGB", "Photo CD", "JPEG history", "Greyscale", "RGBA"]


def method_rows():
    top = max(bpp for _, bpp, _ in METHODS)
    rows = []
    for index, (name, bpp, larger) in enumerate(METHODS):
        ours = " ours" if larger is None else ""
        note = "smallest" if larger is None else f"+{larger:.2f}%"
        rows.append(
            f'<li class="rank{ours}" style="--w:{bpp / top * 100:.1f}%;--i:{index}"><span class="rank-name">{name}</span>'
            f'<span class="rank-bar"></span><span class="rank-bpp">{bpp:.3f}</span><span class="rank-note">{note}</span></li>'
        )
    return "\n".join(rows)


def max_rows(group):
    codecs = DEV["groups"][group]["codecs"]
    shown = [(name, codecs[name]) for name in MAX_ROWS[group]]
    top = max(c["bpsp"] for _, c in shown)
    base = codecs["truepix"]["bytes"]
    rows = []
    for index, (name, c) in enumerate(shown):
        ours = " ours" if name == "truepix" else ""
        note = "smallest" if name == "truepix" else f"+{(c['bytes'] / base - 1) * 100:.2f}%"
        rows.append(
            f'<li class="rank{ours}" style="--w:{c["bpsp"] / top * 100:.1f}%;--i:{index}"><span class="rank-name">{SHORT[name]}</span>'
            f'<span class="rank-bar"></span><span class="rank-bpp">{c["bpsp"]:.3f}</span><span class="rank-note">{note}</span></li>'
        )
    return "\n".join(rows)


def max_towers(group, rival="paq8px-8", scale=3.0):
    """One bar per crop: how much smaller Truepix Max's file was than the rival's, sorted."""
    codecs = DEV["groups"][group]["codecs"]
    ours, theirs = codecs["truepix"]["files"], codecs[rival]["files"]
    saved = sorted(((theirs[k] - ours[k]) / theirs[k] * 100, k) for k in ours)
    bars = "".join(
        f'<i class="{"loss" if pct < 0 else ""}" style="--h:{max(abs(pct) / scale * 100, 1.5):.1f}%;--i:{index}" '
        f'title="DIV2K {stem}: {"paq8px smaller by " + f"{-pct:.2f}" if pct < 0 else f"{pct:.2f}% saved"}"></i>'
        for index, (pct, stem) in enumerate(saved)
    )
    wins = sum(pct > 0 for pct, _ in saved)
    return bars, wins, len(saved), saved


def max_speed_rows(names=("truepix", "paq8px-8L", "paq8px-8", "bmf-s", "jxl-e10", "webp")):
    """Encode and decode seconds per megapixel next to size, for grey and colour."""
    groups = DEV["groups"]

    def cell(group, name, key):
        value = groups[group]["codecs"][name][key]
        return "&asymp; encode" if value is None else f"{value:,.0f}" if value >= 10 else f"{value:.2f}"

    def size(group, name):
        codecs = groups[group]["codecs"]
        return "smallest" if name == "truepix" else f"+{(codecs[name]['bytes'] / codecs['truepix']['bytes'] - 1) * 100:.2f}%"

    rows = []
    for name in names:
        ours = ' class="ours"' if name == "truepix" else ""
        rows.append(f'<tr{ours}><th scope="row">{SHORT[name]}</th><td>{cell("grey", name, "enc_s_per_mp")}</td>'
                    f'<td>{cell("colour", name, "enc_s_per_mp")}</td><td>{cell("colour", name, "dec_s_per_mp")}</td>'
                    f'<td>{size("grey", name)}</td><td>{size("colour", name)}</td></tr>')
    return "\n".join(rows)


def full_table(group):
    """Every codec setting measured on the group, as table rows."""
    codecs = DEV["groups"][group]["codecs"]
    base = codecs["truepix"]["bytes"]
    seconds = lambda v: "&mdash;" if v is None else f"{v:,.0f}" if v >= 10 else f"{v:.2f}"
    rows = []
    for name, c in codecs.items():
        ours = ' class="ours"' if name == "truepix" else ""
        exact = "not checked" if not c["checked"] else "yes" if not c["wrong"] else f"no, {c['wrong']} wrong"
        size = "smallest" if name == "truepix" else f"+{(c['bytes'] / base - 1) * 100:.2f}%"
        label = "Truepix Max" if name == "truepix" else c["label"]
        rows.append(f'<tr{ours}><th scope="row">{label}</th><td>{c["bpsp"]:.3f}</td><td>{size}</td>'
                    f'<td>{seconds(c["enc_s_per_mp"])}</td><td>{seconds(c["dec_s_per_mp"])}</td><td>{exact}</td></tr>')
    return "\n".join(rows)


def savings():
    lines = (PAPER / "data" / "savings.dat").read_text().split("\n")[1:]
    values = [(fields[1], float(fields[2])) for fields in map(str.split, filter(None, lines))]
    bars = "".join(
        f'<i style="--h:{saving / 8 * 100:.1f}%;--i:{index}" title="Image {stem}: {saving:.2f}% saved"></i>'
        for index, (stem, saving) in enumerate(values)
    )
    return bars, values


def speed_rows():
    rows = []
    for name, encode, size in SPEED:
        ours = ' class="ours"' if name == "Truepix" else ""
        rows.append(f"<tr{ours}><th scope=\"row\">{name}</th><td>{encode}</td><td>{size}</td></tr>")
    return "\n".join(rows)


def wall():
    groups = []
    for image in IMAGES:
        cells = "".join(f'<i style="--i:{index}"></i>' for index in range(len(BUILDS) ** 2))
        groups.append(f'<figure class="wall-set"><div class="wall-grid">{cells}</div><figcaption>{image}</figcaption></figure>')
    return "".join(groups)


bars, values = savings()
grey_towers, grey_wins, grey_n, grey_saved = max_towers("grey")
colour_towers, colour_wins, colour_n, colour_saved = max_towers("colour")
page = (HERE / "template.html").read_text(encoding="utf-8")
for key, value in {
    "@@METHODS@@": method_rows(),
    "@@SAVINGS@@": bars,
    "@@LOW@@": f"{values[0][1]:.2f}",
    "@@HIGH@@": f"{values[-1][1]:.2f}",
    "@@SPEED@@": speed_rows(),
    "@@WALL@@": wall(),
    "@@MAX_GREY@@": max_rows("grey"),
    "@@MAX_SPEED@@": max_speed_rows(),
    "@@FULL_GREY@@": full_table("grey"),
    "@@FULL_COLOUR@@": full_table("colour"),
    "@@FULL_COUNT@@": str(len(set(DEV["groups"]["grey"]["codecs"]) | set(DEV["groups"]["colour"]["codecs"])) - 1),
    "@@MAX_GREY_TOWERS@@": grey_towers,
    "@@MAX_WINS@@": f"{grey_wins + colour_wins} OF {grey_n + colour_n}",
    "@@MAX_GREY_WINS@@": f"{grey_wins} of {grey_n}",
    "@@MAX_GREY_BEST@@": f"{grey_saved[-1][0]:.2f}",
    "@@MAX_GREY_CLOSEST@@": f"{grey_saved[0][1]}, the gap was {grey_saved[0][0]:.2f}%",
    "@@MAX_COLOUR_TOWERS@@": colour_towers,
    "@@MAX_COLOUR_WINS@@": f"{colour_wins} of {colour_n}",
    "@@MAX_COLOUR_BEST@@": f"{colour_saved[-1][0]:.2f}",
    "@@MAX_COLOUR_LOSS@@": f"On {colour_saved[0][1]}, the red bar, paq8px was {-colour_saved[0][0]:.2f}% smaller." if colour_saved[0][0] < 0 else "",
    "@@MAX_COLOUR@@": max_rows("colour"),
    "@@BUILDS@@": ", ".join(BUILDS),
    "@@MARK@@": (HERE / "logo.svg").read_text(encoding="utf-8").strip().replace(' role="img" aria-label="Truepix"', ' aria-hidden="true"'),
}.items():
    page = page.replace(key, value)
assert "@@" not in page

(HERE / "index.html").write_text(page, encoding="utf-8")
shutil.copyfile(PAPER / "paper.pdf", HERE / "paper.pdf")
shutil.copyfile(PAPER / "hybrid" / "paper.pdf", HERE / "paper-max.pdf")
shutil.copyfile(HERE.parent / "benchmarks" / "results" / "codecs-dev.png", HERE / "codecs-dev.png")

if len(sys.argv) > 1:  # A copy without the document tags, which the Artifact tool adds itself.
    body = page[page.index("<title>"):].replace("</head>\n<body>\n", "").replace("</body>\n</html>\n", "")
    Path(sys.argv[1]).write_text(body, encoding="utf-8")
