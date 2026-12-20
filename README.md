# Does Prompt Composition Change When to Guide?

**A preliminary equal-denoiser-budget study of standard CFG on six compositional text-to-image tasks.** NYCU Generative AI for Image Synthesis, Fall 2026.

**Proposal at a glance:** 30 stratified prompts, four fixed-cost CFG schedules, 120 paired images, and eight higher-budget diagnostic images. Full, early-half, early-5/7, and late-half CFG satisfy the requested constraints on 12, 11, 11, and 6 of 30 prompts respectively. The task-conditioned lookup has no demonstrated gain in this pilot; spatial constraints remain a difficult case.

[Download the self-contained research proposal and full qualitative gallery](https://github.com/chao-hsiao/prompt-composition-cfg/releases/download/pilot-v0.1/Research_Proposal.html) or [browse the report file](Research_Proposal.html). This repository includes every generated image, image-level semantic judgment, prompt manifest, and generation record. [PROTOCOL.md](PROTOCOL.md) records the pilot design and subsequent diagnostic decisions. [LITERATURE.md](LITERATURE.md) records the closest work and bounds the contribution.

## Motivation and research question

Do ordinary global classifier-free guidance (CFG) schedules influence different compositional capabilities differently when the denoiser budget is fixed? Can this support a lightweight task-conditioned window policy without additional denoiser calls?

Prior research already demonstrates prompt-dependent guidance schedules and semantic computation allocation ([Dynamic CFG](https://arxiv.org/abs/2509.16131), [DIFFSCHED](https://arxiv.org/abs/2612.14925)). The proposed contribution is a controlled low-budget comparison of standard CFG windows on the six GenEval tasks and evaluation of a zero-extra-denoiser task-specific scheduling rule.

This is a candidate companion study to [When to Guide](https://github.com/sauramt/when-to-guide/tree/316a118d2fe0771f58364e8ec454fdedc16c27db). Its reported low-budget early-window benefits use preference and other global image metrics. Here we separately evaluate whether all requested semantic constraints are satisfied. The 128-image pilot is exploratory: it can expose failure modes and motivate a controlled larger study.

## Relation to When to Guide

The [latest reviewed When to Guide configuration](https://github.com/sauramt/when-to-guide/blob/316a118d2fe0771f58364e8ec454fdedc16c27db/configs/test_small.yaml) uses the same three low-budget DDIM settings (6 full-guidance steps, first 4 of 8 and first 5 of 7 guided, weight 11, budget 12). We add a last-4-of-8 control and evaluate explicit compositional criteria.

| At 12 U-Net evaluations | Full 6/6 | Early 4/8 | Early 5/7 |
|---|---:|---:|---:|
| When to Guide — PickScore difference vs full CFG | reference | +0.13 | +0.15 |
| This pilot — exact visual-constraint pass rate | 40.0% | 36.7% | 36.7% |

[When to Guide results](https://github.com/sauramt/when-to-guide/tree/316a118d2fe0771f58364e8ec454fdedc16c27db) report global preference scores on COCO prompts. Our pilot uses GenEval prompts, a single randomized-label AI visual reviewer, and a smaller sample. Both methods share the same compute definition and schedule settings, but their metrics and prompt sets differ. The evidence motivates a test of whether a global preference gain transfers to precise semantic correctness; it does not establish a contradiction between the studies.

## Setup

- SD 1.5 checkpoint revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`
- 512×512, deterministic DDIM (`eta=0`), weight 11 in guided steps, conditional-only weight 1 elsewhere.
- Identical noise for all schedules for a given prompt. Seed = `20261221 + prompt_id + 1000*replicate`.
- Random stratified selection from [GenEval](https://github.com/djghosh13/geneval), 18 calibration prompts (three per task), 12 disjoint holdout prompts (two per task), one noise seed per prompt.
- Evaluated with blinded single AI visual-review judgments using explicit semantic constraints, plus an SSDLite320 COCO detection proxy (threshold 0.4) for four non-color tasks. This is not official GenEval scoring or a human study.

| Schedule | Denoising steps | Guided steps | U-Net evaluations |
|---|---:|---:|---:|
| Full CFG | 6 | 6 | 12 |
| Early 4/8 | 8 | First 4 | 12 |
| Early 5/7 | 7 | First 5 | 12 |
| Late 4/8 | 8 | Last 4 | 12 |

## Preliminary results

All 120 images completed (Apple M4 Pro, PyTorch MPS). The table reports exact requested visual constraints passed, combining pilot and holdout descriptively.

| Task | Full | Early 4/8 | Early 5/7 | Late 4/8 |
|---|---:|---:|---:|---:|
| One object | 4/5 | 4/5 | 4/5 | 3/5 |
| Two objects | 2/5 | 2/5 | 2/5 | 2/5 |
| Counting | 2/5 | 1/5 | 1/5 | 1/5 |
| Color | 3/5 | 3/5 | 3/5 | 0/5 |
| Position | 0/5 | 0/5 | 0/5 | 0/5 |
| Color binding | 1/5 | 1/5 | 1/5 | 0/5 |
| **Total** | **12/30** | **11/30** | **11/30** | **6/30** |

![Task-by-schedule pilot and holdout accuracy](results/combined_results.png)

- At the same compute, the two early windows are close to full CFG by exact visual constraints, while late-only CFG performs worse in this small sample. Early 4/8 and 5/7 each win 1, lose 2, and tie 27 of the paired prompts against full CFG.
- Color and attribute binding suffer when introducing CFG late. Position shows a floor effect at this budget.
- The fitted task-conditioned rule chooses full CFG for every task in calibration and thus reproduces the universal policy on holdout (6/12 for either). No adaptive gain is demonstrated.
- The inexpensive detector proxy yielded 3, 6, 3, and 4 successes out of 20 respectively. The proxy often misses unusual generated objects; it is auxiliary evidence rather than a validated replacement for GenEval evaluation.
- The 30 prompts are too few to establish equivalence, task-specific superiority, or causality. Future experiments should use controlled prompt families (same objects with progressively added attributes and relations), more prompts and seeds, higher budgets, the official GenEval evaluation and independent human annotations.

### Independent holdout

| Split | Full 6/6 | Early 4/8 | Early 5/7 | Late 4/8 |
|---|---:|---:|---:|---:|
| Calibration (18 prompts) | 6/18 | 6/18 | 6/18 | 3/18 |
| Disjoint holdout (12 prompts) | 6/12 | 5/12 | 5/12 | 3/12 |

The 12 held-out prompts were selected before the calibration review was completed and the routing rule was fixed before holdout evaluation. For combined paired comparisons, either early window differs from full by −3.3 percentage points (exploratory paired bootstrap interval −16.7 to +6.7); late differs by −20.0 points (−36.7 to −3.3). The intervals do not establish equivalence or task-dependent superiority. See [paired comparisons](results/paired_comparisons.json) and [image-level scores](results/image_scores.csv).

<details>
<summary>View six fixed paired examples (one per task)</summary>

![Six fixed paired examples from the calibration prompts](results/paired_examples.jpg)

</details>

## Proposed continuation if selected

1. Reuse the equal-budget sampler and schedule settings; add the official GenEval detector/classifier and independently blinded visual checks for disagreement cases.
2. Evaluate the same held-out prompts and noise at budgets 12, 20, and 38, with a controlled prompt-family subset that adds objects, attributes, and relations in stages. Use additional seeds if time permits.
3. Report per-task exact pass rates, paired schedule contrasts, and the overall quality metrics already used by When to Guide. Select a task-to-window rule on validation only, then compare with the best universal policy on a disjoint test set.
4. The research deliverable is a semantic-capability analysis and failure-mode visualization. Any adaptive scheduling improvement is a hypothesis to be tested. The pilot can be integrated as a separate experiment if the group adopts When to Guide.

## Reproduce

For a quick review of the committed evidence, run the standard-library-only verifier (no model download, GPU, or extra packages).

```bash
python3 verify_results.py
```


Install in an isolated Python 3.11 environment. For NVIDIA hardware, install the CUDA build of the compatible PyTorch version before installing remaining dependencies. Generation defaults to CUDA if available, MPS otherwise, then CPU. The model is loaded from the pinned local Hugging Face cache.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python experiment.py --batch 1
python experiment.py --split holdout --batch 1
python make_blind_sheets.py
python make_blind_sheets.py --split holdout
python evaluate_detector.py
python evaluate_detector.py --split holdout
python analyze.py
python analyze.py --split holdout
python router_holdout.py
python floor_diagnostic.py run
python floor_diagnostic.py sheet
python floor_diagnostic.py summarize
python build_report.py
```

If the pinned SD 1.5 files are unavailable, download the public checkpoint with the following command. It retrieves the configuration, tokenizer, and fp16 weights used by the sampler.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5", revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14", allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors", "text_encoder/config.json", "text_encoder/model.fp16.safetensors"])'
```

The existing PNG files are reused by generation scripts. To run generation independently, use a fresh copy of the source and prompt manifests with empty output directories. The exact selected prompt metadata, generated images, generation records, image-level scores, blinded mappings and ratings are included in this repository. The detector downloads public COCO weights automatically. The saved visual ratings are from the pilot AI visual reviewer; a new reviewer can reproduce the blind review independently.

## Files

- `prompts.json`, `holdout_prompts.json` — fixed distinct benchmark prompts.
- `experiment.py`, `floor_diagnostic.py` — direct sampler, actual branch accounting, generation.
- `evaluate_detector.py`, `make_blind_sheets.py` — auxiliary detector and visual-review sheets.
- `analyze.py`, `router_holdout.py`, `build_report.py` — statistics, task routing and shareable report.
- `verify_results.py` — offline consistency checks for the committed prompt pairs, budgets, image files, and reported results.
- `outputs/`, `holdout/outputs/` — full PNGs and generation metadata.
- `blind/`, `holdout/blind/` — randomized inspection sheets, labels, and per-image reviews.
- `results/`, `holdout/results/`, `diagnostic/` — results and figures.


## Exploratory higher-budget diagnostic

After the calibration floor effect, all four previously sampled holdout counting and spatial prompts were tested again at B=38 (full CFG 19/19, early CFG 13/25), with identical initial noise to B=12. Eight additional images completed, bringing the total to 128.

| Policy | B=12 | B=38 |
|---|---:|---:|
| Full | 2/4 | 2/4 |
| Early | 1/4 | 2/4 |

Both B=38 methods generated the donut below the cat, which all B=12 methods missed. The full CFG sample of three people passed at B=12 but contained four or more people at B=38. Increased budget can fix one semantic failure while failing another. These four targeted prompts are a diagnostic, not an unbiased estimate of budget effects.

![Selected higher-budget diagnostic, all four fixed cases](results/budget_diagnostic.jpg)

## Key references

- [Dynamic Classifier-Free Diffusion Guidance via Online Feedback](https://arxiv.org/abs/2509.16131) (ICLR 2026) — the nearest prompt-dependent guidance study.
- [DIFFSCHED](https://arxiv.org/abs/2612.14925) (2026) — semantic regional compute scheduling.
- [Geometric Decomposition of Generative Feature Shift](https://arxiv.org/abs/2611.36791) (2026) — early/late equal-window comparison on SDXL.
- [GenEval](https://arxiv.org/abs/2310.11513) — compositional evaluation tasks; [LITERATURE.md](LITERATURE.md) contains the extended review.

## Attribution

The six-tag prompt metadata and relative-position scoring convention are credited to [GenEval](https://github.com/djghosh13/geneval/tree/af4902f24d3ca90ebbb446dd9891a59e0f82725f). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the upstream license notice. All visual results are generated with the pinned SD 1.5 checkpoint.
