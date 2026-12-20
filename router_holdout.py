"""Fit the zero-extra-denoiser task lookup and test it on the disjoint holdout."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICIES = ["full_6", "early_4of8", "early_5of7", "late_4of8"]


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    calibration = read(ROOT / "results/summary.csv")
    grouped = {(r["tag"], r["policy"]): int(r["visual_pass"]) for r in calibration}
    tags = list(dict.fromkeys(r["tag"] for r in calibration if r["tag"] != "all"))
    universal = max(POLICIES, key=lambda p: grouped["all", p])
    by_task = {}
    for tag in tags:
        best = max(POLICIES, key=lambda p: grouped[tag, p])
        by_task[tag] = best if grouped[tag, best] > grouped[tag, universal] else universal
    output = dict(universal=universal, by_task=by_task, calibration_n=18)
    holdout = ROOT / "holdout/results/image_scores.csv"
    if holdout.exists():
        rows = read(holdout)
        samples = {(r["prompt_id"],r["replicate"]):r["tag"] for r in rows}
        scores = {(r["prompt_id"],r["replicate"],r["policy"]):int(r["visual_pass"]) for r in rows}
        baseline, condition = [], []
        for (pid,rep),tag in samples.items():
            baseline.append(scores[pid,rep,universal])
            condition.append(scores[pid,rep,by_task[tag]])
        output["holdout"] = dict(n=len(samples), universal_pass=sum(baseline),
                                task_conditioned_pass=sum(condition),
                                task_wins=sum(b>a for a,b in zip(baseline,condition)),
                                task_losses=sum(b<a for a,b in zip(baseline,condition)))
    (ROOT/"results/router.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output,indent=2))


if __name__ == "__main__":
    main()
