"""Aggregate paired pilot results and generate reviewable figures."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["pilot", "holdout"], default="pilot")
args = parser.parse_args()
ROOT = PROJECT if args.split == "pilot" else PROJECT / "holdout"
PROMPTS = PROJECT / ("prompts.json" if args.split == "pilot" else "holdout_prompts.json")
POLICIES = ["full_6", "early_4of8", "early_5of7", "late_4of8"]
NAMES = ["Full 6/6", "Early 4/8", "Early 5/7", "Late 4/8"]
TAGS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
TAG_NAMES = ["One object", "Two objects", "Count", "Color", "Position", "Color binding"]


def read(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    rows = read("outputs/generation.csv")
    key = {(r["prompt_id"], r["replicate"], r["label"]): r for r in read("blind/key.csv")}
    verdict = {(r["prompt_id"], r["replicate"], r["label"]): r for r in read("blind/visual_ratings.csv")}
    assert set(key) == set(verdict), (set(key) - set(verdict), set(verdict) - set(key))
    visual = {r["image"]: verdict[k] for k, r in key.items()}
    detector = {r["image"]: r for r in read("outputs/detector_scores.csv")}
    assert len(rows) == len(visual) == len(set(r["image"] for r in rows))
    assert all(int(r["unet_evaluations"]) == 12 for r in rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    summary = []
    by_tag = defaultdict(list)
    for r in rows:
        row = dict(r)
        row["visual_pass"] = int(visual[r["image"]]["passed"])
        row["visual_note"] = visual[r["image"]]["note"]
        row["detector_pass"] = int(detector[r["image"]]["passed"]) if r["image"] in detector else ""
        by_tag[r["tag"], r["policy"]].append(row)
        summary.append(row)
    with (out / "image_scores.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    table = []
    for tag in TAGS + ["all"]:
        for policy in POLICIES:
            items = by_tag[tag, policy] if tag != "all" else [r for r in summary if r["policy"] == policy]
            auto = [r["detector_pass"] for r in items if r["detector_pass"] != ""]
            timing = [float(r["seconds_per_image"]) for r in items]
            table.append(dict(tag=tag, policy=policy, visual_n=len(items),
                              visual_pass=sum(r["visual_pass"] for r in items),
                              detector_n=len(auto), detector_pass=sum(auto) if auto else "",
                              median_seconds=round(float(np.median(timing)), 3)))
    with (out / "summary.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    lookup = {(r["tag"], r["policy"]): r for r in table}
    a = np.array([[lookup[t, p]["visual_pass"] / lookup[t, p]["visual_n"] for p in POLICIES] for t in TAGS])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    mat = ax.imshow(a, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(4), NAMES)
    ax.set_yticks(range(6), TAG_NAMES)
    for i, t in enumerate(TAGS):
        for j, p in enumerate(POLICIES):
            r = lookup[t, p]
            ax.text(j, i, f"{r['visual_pass']}/{r['visual_n']}", ha="center", va="center",
                    color="white" if a[i, j] > 0.6 else "#142742", fontsize=15, fontweight="bold")
    ax.set_title("Exact prompt constraints by CFG schedule", weight="bold", fontsize=16, pad=17)
    fig.colorbar(mat, ax=ax, label="AI visual-review pass rate", fraction=.035, pad=.03)
    fig.text(.1, .02, "SD 1.5 · 12 U-Net evaluations per image · fixed weight 11 · exploratory pilot", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(out / "task_results.png", dpi=170)
    plt.close(fig)

    # Fixed, non-cherry-picked illustrative grid: first randomly sampled prompt
    # for each tag, first replicate, every policy.
    metadata = json.loads(PROMPTS.read_text())
    first = [next(r for r in metadata if r["tag"] == t) for t in TAGS]
    im_size = 288
    width = 4 * (im_size + 12) + 12
    gallery = Image.new("RGB", (width, 68 + 6 * (im_size + 52)), "#ffffff")
    draw = ImageDraw.Draw(gallery)
    from matplotlib.font_manager import findfont
    fontfile = findfont("DejaVu Sans") if not Path("/System/Library/Fonts/Supplemental/Arial.ttf").exists() else "/System/Library/Fonts/Supplemental/Arial.ttf"
    title = ImageFont.truetype(fontfile, 24)
    label = ImageFont.truetype(fontfile, 16)
    draw.text((12, 3), "Same prompt and noise, equal 12 U-Net evaluations", fill="#142742", font=title)
    for j, name in enumerate(NAMES):
        draw.text((12 + j*(im_size+12), 36), name, fill="#142742", font=label)
    score_map = {r["image"]: r["visual_pass"] for r in summary}
    for i, r in enumerate(first):
        y = 68 + i * (im_size + 52)
        draw.text((12, y), f"{r['tag']} | {r['prompt']}", fill="#142742", font=label)
        for j, p in enumerate(POLICIES):
            filename = f'{r["prompt_id"]:03d}_r0_{p}.png'
            x = 12 + j*(im_size+12)
            with Image.open(ROOT/"outputs"/filename) as img:
                gallery.paste(img.resize((im_size, im_size)), (x, y+22))
            passed = score_map[filename]
            draw.text((x, y+22+im_size+2), "PASS" if passed else "FAIL",
                      fill="#25734e" if passed else "#9e3030", font=label)
    gallery.save(out/"paired_examples.jpg", quality=94)
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
