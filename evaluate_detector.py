"""COCO detector proxy for the GenEval non-color tasks (not official GenEval)."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights

PROJECT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["pilot", "holdout"], default="pilot")
args = parser.parse_args()
ROOT = PROJECT if args.split == "pilot" else PROJECT / "holdout"
PROMPTS = PROJECT / ("prompts.json" if args.split == "pilot" else "holdout_prompts.json")
THRESHOLD = 0.4
TAGs = {"single_object", "two_object", "counting", "position"}


def relative_position(a, b):
    """Dominant offset after subtracting 0.1 of combined object dimensions."""
    a, b = np.array(a), np.array(b)
    ac, bc = (a[:2] + a[2:]) / 2, (b[:2] + b[2:]) / 2
    offset = ac - bc
    norm = np.linalg.norm(offset)
    if norm == 0:
        return set()
    extent = (a[2:] - a[:2]) + (b[2:] - b[:2])
    dx, dy = np.sign(offset) * np.maximum(np.abs(offset) - 0.1 * extent, 0) / norm
    return {name for name, passed in [
        ("left of", dx < -0.5), ("right of", dx > 0.5),
        ("above", dy < -0.5), ("below", dy > 0.5)
    ] if passed}


def score(objects, meta):
    groups = []
    issues = []
    for req in meta["include"]:
        found = objects[req["class"]][:req["count"]]
        if len(found) < req["count"]:
            issues.append(f"{req['class']}: {len(found)} < {req['count']}")
        if "position" in req:
            relation, target = req["position"]
            if not found or not groups[target] or not all(
                relation in relative_position(a, b) for a in found for b in groups[target]
            ):
                issues.append(f"{req['class']}: missing relation {relation}")
        groups.append(found)
    for req in meta.get("exclude", []):
        if len(objects[req["class"]]) >= req["count"]:
            issues.append(f"too many {req['class']}: {len(objects[req['class']])}")
    return int(not issues), "; ".join(issues)


def main():
    torch.set_num_threads(4)
    metadata = {str(row["prompt_id"]): row for row in json.loads(PROMPTS.read_text())}
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    transform = weights.transforms()
    categories = weights.meta["categories"]
    rows = list(csv.DictReader((ROOT / "outputs/generation.csv").open()))
    rows = [r for r in rows if r["tag"] in TAGs]
    existing_file = ROOT / "outputs/detector_scores.csv"
    # Score each existing image once. If generation is still running, an
    # additional invocation scores newly completed images.
    done = {r["image"] for r in csv.DictReader(existing_file.open())} if existing_file.exists() else set()
    with existing_file.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "image", "prompt_id", "replicate", "tag", "policy", "passed", "failure_reason", "detected"
        ])
        if not done:
            writer.writeheader()
        for row in rows:
            if row["image"] in done:
                continue
            with Image.open(ROOT / "outputs" / row["image"]) as im:
                tensor = transform(im.convert("RGB"))
            with torch.inference_mode():
                pred = model([tensor])[0]
            objects = defaultdict(list)
            detections = []
            for box, label, conf in zip(pred["boxes"], pred["labels"], pred["scores"]):
                if float(conf) < THRESHOLD:
                    continue
                name = categories[int(label)]
                objects[name].append(box.tolist())
                detections.append({"class": name, "score": round(float(conf), 3), "box": [round(float(x), 1) for x in box]})
            passed, reason = score(objects, metadata[row["prompt_id"]])
            writer.writerow({k: row[k] for k in ["image", "prompt_id", "replicate", "tag", "policy"]} |
                            dict(passed=passed, failure_reason=reason, detected=json.dumps(detections)))
            stream.flush()
            print(row["image"], passed, flush=True)


if __name__ == "__main__":
    main()
