# Does Prompt Composition Change When to Guide?
## Pre-registered pilot plan (before image inspection)

**Question:** Under an identical number of denoiser evaluations, does the relative benefit of early CFG depend on the requested compositional capability (object presence, multiple objects, count, color, spatial position, attribute binding)?

**Motivation:** CFG timing studies generally use global quality/alignment or preference scores. Prompt-dependent guidance and compositional computation scheduling already exist; our proposed narrower contribution is a controlled, training-free, equal-denoiser-budget comparison of ordinary global CFG windows by compositional task on the same pretrained model. A task-adaptive window is a follow-up hypothesis, not a demonstrated new method.

**Model:** Stable Diffusion 1.5, revision 451f4fe16113bff5a5d2269ed5ad43b0592e9a14, 512x512, DDIM eta=0, guidance scale 11.0 in guided steps and 1 otherwise. One U-Net row per conditional pass, one extra row per guided step; every strategy spends exactly 12 evaluations. Same prompt and CPU-generated initial noise for each schedule.

| Configuration | Total steps | Guided steps | U-Net evals |
|---|---:|---:|---:|
| full_6 | 6 | 6 | 12 |
| early_4of8 | 8 | first 4 | 12 |
| early_5of7 | 7 | first 5 | 12 |
| late_4of8 | 8 | last 4 | 12 |

**Sample:** GenEval metadata (djghosh13/geneval commit af4902f24d3ca90ebbb446dd9891a59e0f82725f), three prompts independently sampled without replacement from each of its six tags using a fixed local sampling seed, before generation. The exact sampled metadata and source line indices are versioned in prompts.json. Prompt ids are zero-based lines in evaluation_metadata.jsonl. Seed = 20261221 + prompt_id + 1000 * replicate. First replicate has 18 prompts × four schedules = 72 images; a second replicate can test seed sensitivity. No cherry-picked prompts or generated outputs.

**Measurements:** Primary pilot is blinded visual constraint accuracy (all requested properties present; exact count for counting, correct relative position, correct colors on objects). Object identities/use of color judged by a single AI visual reviewer, not independent human labels or the official GenEval model. Also run a fixed pretrained COCO object detector on the object/count/position tasks as an independent imperfect proxy; declare detector threshold and rules. Report denominators, raw votes, and disagreements. Timing is exploratory (one machine and batch shape), identical compute is controlled by actual per-sample denoiser-row accounting.

**Interpretation:** Compare the success rate for each tag, and early-vs-full difference across tags. Do not infer a reliable interaction or equivalence from three prompts/tag. Estimate effects with paired prompt bootstrap after expanding, not independent image tests. Compare early_4of8 vs late_4of8 to isolate timing with the same number of steps, and compare all three against full_6 for the budget trade-off. Prompt metadata is the task label, not a natural-language complexity classifier.

**Next experiment:** Stratified train/validation/test prompt split; pre-select a schedule per task on validation using exact-constraint accuracy and evaluate the task-conditioned schedule on holdout prompts against the single best fixed schedule at B=12 and B=20 (same weight grid, additional seeds, DDIM and DPM-Solver++). Use official GenEval evaluation plus blind human checks; account for any routing overhead and report category-wise confidence intervals. No added model training required.

### Small held-out follow-up (specified before complete pilot review)

Independently sample two additional prompts per tag from the unused GenEval metadata with random.Random(20261221). The pilot is exploratory calibration and the new prompts are disjoint from it. Select the universal policy by highest total pilot visual pass count (tie order full_6, early_4of8, early_5of7, late_4of8). Select a policy for each task only if it beats that universal policy on the task's pilot prompts; otherwise retain the universal policy. On the 12 unused prompts, use seed 20261221 + prompt_id and compare the task lookup against the universal policy, with exactly 12 evaluations for both. If both choose the same policy, reuse the one paired image and score it once. Randomize the order of the distinct images before AI review. This uses the GenEval task tag as an oracle label (no natural language task classifier implemented). Results are exploratory and very small; because the heldout tasks contain only two prompts each, they cannot substantiate superiority. This is a proof of concept of a fitted zero-extra-denoiser routing rule, not a new learned guidance algorithm.

**Follow-up decision after observing the pilot:** the fitted lookup retained the universal policy for every tag (no task-wise improvement in the small pilot). Rather than generating the exact same policy twice, run all four fixed policies on the pre-sampled, disjoint holdout of 12 prompts at B=12. The router is evaluated exactly as fitted, with no retuning on holdout labels. Report the four schedules separately on both splits and pool only as a descriptive, non-confirmatory summary.

### Post-pilot floor-effect diagnostic

The 12-evaluation calibration set produced zero visual passes for both counting and spatial position across all four schedules. Before viewing the holdout counting results, add a targeted exploratory diagnostic on the four pre-sampled held-out counting/position prompts only: full CFG with 19 DDIM steps versus early CFG with 25 steps, the first 13 guided. Both use exactly 38 U-Net evaluations, weight 11, and the same initial noise as the B=12 runs. This asks whether increasing the evaluation budget restores semantic constraint adherence, not whether this selected subset establishes a general budget effect. All four prompts are included regardless of outcome.
