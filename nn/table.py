"""Print a markdown table of every run's dev result: python nn/table.py"""
import glob, json, os

rows = []
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "*", "result.json"))):
    r = json.load(open(f)); c = r["cfg"]; d = r["dev"]
    win = f"R{c['R']} C{c['C']} / PR{c['PR']} PC{c['PC']}"
    rows.append((d["rgb"], f"| {os.path.basename(os.path.dirname(f))} | {win} | {'x'.join(map(str, c['hidden']))} | {c['K']} | {c['norm']} "
                 f"| {max(r['macs']) / 1000:.0f}k | {r['minutes']:.0f} | {d['G']:.4f} | {d['R']:.4f} | {d['B']:.4f} | {d['grey']:.4f} "
                 f"| {d['rgb']:.4f} | {100 * d['vs_truepix_grey']:+.2f}% | {100 * d['vs_truepix_rgb']:+.2f}% |"))
print("| run | window cur / earlier | hidden | K | norm | MACs (B) | min | G | R | B | grey | rgb | grey vs TP | rgb vs TP |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, line in sorted(rows, reverse=True):
    print(line)
