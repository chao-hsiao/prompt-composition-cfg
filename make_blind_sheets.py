"""Create prompt-aligned, randomized sheets for scoring semantic constraints."""
import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["pilot", "holdout"], default="pilot")
args = parser.parse_args()
ROOT = PROJECT if args.split == "pilot" else PROJECT / "holdout"
PROMPTS = PROJECT / ("prompts.json" if args.split == "pilot" else "holdout_prompts.json")
POLICIES = ["full_6", "early_4of8", "early_5of7", "late_4of8"]
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"


def main():
    metadata = json.loads(PROMPTS.read_text())
    out = ROOT / "outputs"
    target = ROOT / "blind"
    target.mkdir(exist_ok=True)
    size = 320
    from matplotlib.font_manager import findfont
    font_path = FONT if Path(FONT).exists() else findfont("DejaVu Sans")
    heading = ImageFont.truetype(font_path, 20)
    label = ImageFont.truetype(font_path, 17)
    records = []
    for tag in dict.fromkeys(r["tag"] for r in metadata):
        prompts = [r for r in metadata if r["tag"] == tag]
        for rep in (0, 1):
            if not all((out / f'{r["prompt_id"]:03d}_r{rep}_{policy}.png').exists()
                       for r in prompts for policy in POLICIES):
                continue
            canvas = Image.new("RGB", (4 * (size + 12) + 12, len(prompts) * (size + 62) + 28), "#ffffff")
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 4), f"{tag} / replicate {rep} | exact requested constraints", fill="#162338", font=label)
            for row_no, row in enumerate(prompts):
                pid = row["prompt_id"]
                y = row_no * (size + 62) + 30
                draw.text((12, y), f'{pid}: {row["prompt"]}', fill="#162338", font=heading)
                order = POLICIES.copy()
                random.Random(8187 + pid + 1000 * rep).shuffle(order)
                for i, policy in enumerate(order):
                    name = chr(65 + i)
                    x = 12 + i * (size + 12)
                    filename = f'{pid:03d}_r{rep}_{policy}.png'
                    with Image.open(out / filename) as im:
                        canvas.paste(im.resize((size, size)), (x, y + 30))
                    draw.text((x, y + 30 + size + 3), f"{pid}-{name}", fill="#162338", font=label)
                    records.append(dict(tag=tag, replicate=rep, prompt_id=pid, label=name, policy=policy, image=filename))
            canvas.save(target / f"{tag}_r{rep}.jpg", quality=95)
    if records:
        with (target / "key.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
