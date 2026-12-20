# Does Prompt Composition Change When to Guide?

**A preliminary equal-denoiser-budget study of standard CFG on six compositional text-to-image tasks.** NYCU Generative AI for Image Synthesis, Fall 2026.

[Download the self-contained research proposal and full qualitative gallery](https://github.com/chao-hsiao/prompt-composition-cfg/releases/download/pilot-v0.1/Research_Proposal.html) or [browse the report file](Research_Proposal.html). This repository includes every generated image, image-level semantic judgment, prompt manifest, and generation record. [PROTOCOL.md](PROTOCOL.md) records the pilot design and subsequent diagnostic decisions. [LITERATURE.md](LITERATURE.md) records the closest work and bounds the contribution.

## Motivation and research question

Do ordinary global classifier-free guidance (CFG) schedules influence different compositional capabilities differently when the denoiser budget is fixed? Can this support a lightweight task-conditioned window policy without additional denoiser calls?

Prior research already demonstrates prompt-dependent guidance schedules and semantic computation allocation ([Dynamic CFG](https://arxiv.org/abs/2509.16131), [DIFFSCHED](https://arxiv.org/abs/2612.14925)). The proposed contribution is a controlled low-budget comparison of standard CFG windows on the six GenEval tasks and evaluation of a zero-extra-denoiser task-specific scheduling rule.

This is a candidate companion study to [When to Guide](https://github.com/sauramt/when-to-guide/tree/316a118d2fe0771f58364e8ec454fdedc16c27db). Its reported low-budget early-window benefits use preference and other global image metrics. Here we separately evaluate whether all requested semantic constraints are satisfied. The 128-image pilot is exploratory: it can expose failure modes and motivate a controlled larger study.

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

![Six fixed paired examples from the calibration prompts](results/paired_examples.jpg)

- At the same compute, the two early windows are close to full CFG by exact visual constraints, while late-only CFG performs worse in this small sample. Early 4/8 and 5/7 each win 1, lose 2, and tie 27 of the paired prompts against full CFG.
- Color and attribute binding suffer when introducing CFG late. Position shows a floor effect at this budget.
- The fitted task-conditioned rule chooses full CFG for every task in calibration and thus reproduces the universal policy on holdout (6/12 for either). No adaptive gain is demonstrated.
- The inexpensive detector proxy yielded 3, 6, 3, and 4 successes out of 20 respectively. The proxy often misses unusual generated objects; it is auxiliary evidence rather than a validated replacement for GenEval evaluation.
- The 30 prompts are too few to establish equivalence, task-specific superiority, or causality. Future experiments should use controlled prompt families (same objects with progressively added attributes and relations), more prompts and seeds, higher budgets, the official GenEval evaluation and independent human annotations.

## Reproduce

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

If the pinned SD 1.5 files are unavailable, download the public checkpoint with `huggingface_hub.snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5", revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14")` (requires disk space). The exact selected prompt metadata, generated images, generation records, image-level scores, blinded mappings and ratings are included in this repository. The detector downloads public COCO weights automatically. The saved visual ratings are from the pilot AI visual reviewer; a new reviewer can reproduce the blind review independently.

## Files

- `prompts.json`, `holdout_prompts.json` — fixed distinct benchmark prompts.
- `experiment.py`, `floor_diagnostic.py` — direct sampler, actual branch accounting, generation.
- `evaluate_detector.py`, `make_blind_sheets.py` — auxiliary detector and visual-review sheets.
- `analyze.py`, `router_holdout.py`, `build_report.py` — statistics, task routing and shareable report.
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

## Attribution

The six-tag prompt metadata and relative-position scoring convention are credited to [GenEval](https://github.com/djghosh13/geneval/tree/af4902f24d3ca90ebbb446dd9891a59e0f82725f). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the upstream license notice. All visual results are generated with the pinned SD 1.5 checkpoint.
