# Related work and novelty assessment (2026-12-21)

## Closest papers

1. **Papalampidi et al., Dynamic Classifier-Free Diffusion Guidance via Online Feedback** (ICLR 2026).
   [Paper](https://arxiv.org/html/2509.16131v2), especially Sections 5.2–5.3 and Appendix A.3.
   This is the strongest overlap. It uses greedy per-step guidance-weight search with learned latent evaluators for prompt alignment, visual quality, preference, text rendering, and numerical reasoning. It shows different capabilities favor different schedules: text rendering benefits from later guidance, numbers can benefit from lower early guidance. The proposed study therefore cannot claim prompt-dependent timing itself as novel. Our narrower question fixes the actual U-Net evaluation budget and evaluates ordinary global CFG windows by compositional capability without additional online evaluator calls or policy training.

2. **Liu et al., DIFFSCHED: Closed-Loop Semantic Computation Scheduling for Efficient Compositional Text-to-Image Generation** (Dec 9, 2026 preprint).
   [Paper](https://arxiv.org/abs/2612.14925). Adapts regional denoising and semantic review with a trigger and agent scheduler on SDXL, evaluated on GenEval 2 and T2I-CompBench++. It directly overlaps the broader goal of allocating compute to semantic needs and reports fewer denoiser evaluations than regional scheduling baselines. Our comparison deliberately isolates the ordinary global CFG conditional/unconditional branch and uses no regional denoising or agents.

3. **Zhang et al., How Much To Guide: Revisiting Adaptive Guidance** (2025).
   [Paper](https://arxiv.org/abs/2506.08351). Step AG uses guidance only in a first fraction of timesteps. Our early windows are variants of this already-known baseline.

4. **Kynkäänniemi et al., Applying Guidance in a Limited Interval Improves Sample and Distribution Quality** (NeurIPS 2024).
   [Paper](https://arxiv.org/abs/2404.07724). Restricts guidance to a middle noise interval. This motivates testing timing, with equal guided step counts for early versus late.

5. **Yi & Wang, Geometric Decomposition of Generative Feature Shift with an Application to CFG Scheduling** (Nov 27, 2026 preprint).
   [Paper](https://arxiv.org/abs/2611.36791). Compares early and late five-update windows within a shared middle-noise interval of SDXL and reports requested-category detection 68.2% vs 43.9%. A close precedent for equal-window-cost object occurrence; it does not establish the relative behavior of all six GenEval task types in SD 1.5 at a strict twelve-evaluation budget.

6. **Jiang & Ma, Distribution-Guided Classifier-Free Guidance** (Dec 9, 2026 revision).
   [Paper](https://arxiv.org/html/2607.19725v3). Redistributes total guidance strength across time, with tests on SD 1.5/2.1/XL at several sampling budgets. Its integral of guidance strength is a different constraint from the actual count of conditional/unconditional U-Net evaluations.

7. **Ghosh et al., GenEval** (2023).
   [Paper](https://arxiv.org/abs/2310.11513), [benchmark](https://github.com/djghosh13/geneval).
   Evaluates object co-occurrence, count, position, and color via object detectors and other classifiers. This study samples six tags from the public evaluation prompts but uses a pilot evaluation (blinded AI visual assessment and a small COCO detector proxy), not the official scoring pipeline.

8. **Huang et al., T2I-CompBench++** (2025 revision).
   [Paper](https://arxiv.org/abs/2307.06350v3). A larger compositionality benchmark with more complex attributes, relations, and count tasks; suitable for an extended validation.

9. **When to Guide**, Group 8 project.
   [Reviewed commit](https://github.com/sauramt/when-to-guide/tree/316a118d2fe0771f58364e8ec454fdedc16c27db). Already measures global CFG schedules using equal numbers of U-Net evaluations across budgets on SD 1.5. This pilot extends the same type of accounting to explicit semantic constraints rather than average quality/preference.

## Defensible research claim

The literature already establishes prompt-adaptive guidance and semantic compute scheduling. This is an exploratory study of **whether changing the timing of standard global CFG at a fixed, very small compute budget has systematically different effects across compositional task types**, and whether this can enable a zero-overhead task-conditioned schedule. No claim of first-ever prompt-adaptive CFG or state-of-the-art performance is supported. The novelty search is limited; a negative result is informative because a simple universal schedule may already suffice.
