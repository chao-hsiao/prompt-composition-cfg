"""Check the archived experiment without PyTorch or model downloads."""
import csv
import json
import struct
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICIES = {"full_6": (6, 6), "early_4of8": (8, 4),
            "early_5of7": (7, 5), "late_4of8": (8, 4)}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_png(path):
    with path.open("rb") as stream:
        header = stream.read(24)
    assert header[:8] == b"\x89PNG\r\n\x1a\n", path
    assert header[12:16] == b"IHDR", path
    assert struct.unpack(">II", header[16:24]) == (512, 512), path


def check_split(base, manifest, count):
    metadata = {str(p["prompt_id"]): p for p in json.loads(manifest.read_text())}
    assert len(metadata) == count
    assert set(Counter(p["tag"] for p in metadata.values()).values()) == {count // 6}
    rows = read_csv(base / "outputs/generation.csv")
    ratings = read_csv(base / "results/image_scores.csv")
    key = read_csv(base / "blind/key.csv")
    blind = read_csv(base / "blind/visual_ratings.csv")
    assert len(rows) == len(ratings) == len(key) == len(blind) == count * len(POLICIES)
    indexed = {(r["prompt_id"], r["policy"]): r for r in rows}
    scores = {r["image"]: r for r in ratings}
    blind_scores = {(r["prompt_id"], r["replicate"], r["label"]): r for r in blind}
    assert len({r["image"] for r in rows}) == len(indexed) == len(scores) == len(blind_scores) == len(rows)
    for row in key:
        rating = blind_scores[row["prompt_id"], row["replicate"], row["label"]]
        assert scores[row["image"]]["visual_pass"] == rating["passed"]
    for pid, prompt in metadata.items():
        seeds = set()
        for policy, (steps, guided_steps) in POLICIES.items():
            row = indexed[pid, policy]
            assert (row["prompt"], row["tag"]) == (prompt["prompt"], prompt["tag"])
            assert int(row["steps"]) == steps
            assert int(row["guidance_steps"]) == guided_steps
            assert int(row["unet_evaluations"]) == steps + guided_steps == 12
            seed = int(row["seed"])
            assert seed == 20261221 + int(pid) + 1000 * int(row["replicate"])
            seeds.add(seed)
            check_png(base / "outputs" / row["image"])
            assert scores[row["image"]]["visual_pass"] in ("0", "1")
        assert len(seeds) == 1
    summary = read_csv(base / "results/summary.csv")
    for report in summary:
        matching = [r for r in ratings if r["policy"] == report["policy"]
                    and (report["tag"] == "all" or r["tag"] == report["tag"])]
        assert len(matching) == int(report["visual_n"])
        assert sum(int(r["visual_pass"]) for r in matching) == int(report["visual_pass"])
    print(f"{base.name}: {count} complete matched prompts / {len(rows)} images")
    return metadata, ratings


def main():
    pilot, p = check_split(ROOT, ROOT / "prompts.json", 18)
    holdout, h = check_split(ROOT / "holdout", ROOT / "holdout_prompts.json", 12)
    assert set(pilot).isdisjoint(holdout)
    for rec in read_csv(ROOT / "results/combined_summary.csv"):
        matching = [r for r in p + h if r["policy"] == rec["policy"]
                    and (rec["tag"] == "all" or r["tag"] == rec["tag"])]
        assert len(matching) == int(rec["n"])
        assert sum(int(r["visual_pass"]) for r in matching) == int(rec["pass_count"])
    diagnostic = read_csv(ROOT / "diagnostic/generation.csv")
    assert len(diagnostic) == len(read_csv(ROOT / "diagnostic/scores.csv")) == 8
    expected = {pid for pid, p in holdout.items() if p["tag"] in ("counting", "position")}
    assert {(r["prompt_id"], r["policy"]) for r in diagnostic} == {
        (pid, policy) for pid in expected for policy in ("full_19", "early_13of25")
    }
    for row in diagnostic:
        assert int(row["budget"]) == 38
        assert int(row["seed"]) == 20261221 + int(row["prompt_id"])
        check_png(ROOT / "diagnostic" / row["image"])
    totals = {r["policy"]: int(r["pass_count"]) for r in read_csv(ROOT / "results/combined_summary.csv")
              if r["tag"] == "all"}
    print("Verified 128 PNG headers, disjoint prompts, paired seeds, U-Net budgets, and result totals.")
    print("B=12 visual passes (n=30 per policy):", json.dumps(totals))


if __name__ == "__main__":
    main()
