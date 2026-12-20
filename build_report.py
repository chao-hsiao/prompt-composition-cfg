"""Build a portable, self-contained HTML research proposal and evidence gallery."""
import base64
import csv
import html
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
POLICIES = ["full_6", "early_4of8", "early_5of7", "late_4of8"]
DISPLAY = dict(zip(POLICIES, ["Full CFG · 6/6", "Early CFG · 4/8", "Early CFG · 5/7", "Late CFG · 4/8"]))
TAGS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
TAG_NAMES = dict(zip(TAGS, ["One object", "Two objects", "Counting", "Color", "Position", "Color binding"]))


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def esc(value):
    return html.escape(str(value))


def img64(path, size=320):
    with Image.open(path) as image:
        image.thumbnail((size,size))
        buff = io.BytesIO()
        image.convert("RGB").save(buff, format="JPEG", quality=85, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buff.getvalue()).decode()


def stats(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["tag"],r["policy"]].append(r)
    table = []
    for t in TAGS + ["all"]:
        for p in POLICIES:
            data = grouped[t,p] if t != "all" else [r for r in rows if r["policy"] == p]
            auto = [int(r["detector_pass"]) for r in data if r["detector_pass"] != ""]
            table.append(dict(tag=t, policy=p, n=len(data),
                              pass_count=sum(int(r["visual_pass"]) for r in data),
                              detector_n=len(auto), detector_pass=sum(auto)))
    return table


def table_html(rows, detector=False):
    d = {(r["tag"], r["policy"]):r for r in rows}
    h = '<table><thead><tr><th>Task</th>' + ''.join(f'<th>{esc(DISPLAY[p])}</th>' for p in POLICIES) + '</tr></thead><tbody>'
    for tag in TAGS + ["all"]:
        h += f'<tr class="{"total" if tag=="all" else ""}"><th>{esc(TAG_NAMES.get(tag,"Overall"))}</th>'
        for policy in POLICIES:
            r = d[tag,policy]
            n = r["detector_n"] if detector else r["n"]
            k = r["detector_pass"] if detector else r["pass_count"]
            h += f'<td>{k}/{n} <small>({100*k/n:.0f}%)</small></td>' if n else '<td>—</td>'
        h += '</tr>'
    return h+'</tbody></table>'


def paired(rows):
    by_id = defaultdict(dict)
    for r in rows:
        by_id[r["prompt_id"],r["replicate"]][r["policy"]] = int(r["visual_pass"])
    output = {}
    for p in POLICIES[1:]:
        d = np.array([item[p]-item["full_6"] for item in by_id.values()])
        rng = np.random.default_rng(20261221)
        means = d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
        output[p] = dict(n=len(d), wins=int((d>0).sum()), losses=int((d<0).sum()),
                         ties=int((d==0).sum()), delta=float(d.mean()),
                         ci=[float(x) for x in np.quantile(means,[.025,.975])])
    return output


def gallery(rows, base):
    metadata_file = ROOT / ("prompts.json" if base == ROOT else "holdout_prompts.json")
    metadata = json.loads(metadata_file.read_text())
    data = {(r["prompt_id"],r["policy"]):r for r in rows}
    sections = []
    for t in TAGS:
        sections.append(f'<h3>{esc(TAG_NAMES[t])}</h3>')
        for r in [x for x in metadata if x["tag"] == t]:
            pid = str(r["prompt_id"])
            sections.append(f'<p class="prompt">{esc(r["prompt"])} <small>GenEval #{pid}</small></p><div class="grid">')
            for policy in POLICIES:
                item = data[pid,policy]
                passed = int(item["visual_pass"])
                sections.append(f'<figure><img src="{img64(base/"outputs"/item["image"])}" alt="{esc(r["prompt"])} generated with {esc(DISPLAY[policy])}"><figcaption>{esc(DISPLAY[policy])}<span class="{"pass" if passed else "fail"}">{"PASS" if passed else "FAIL"}</span><small>{esc(item["visual_note"])}</small></figcaption></figure>')
            sections.append('</div>')
    return ''.join(sections)


def make_plot(merged):
    d = {(r["tag"],r["policy"]):r for r in merged}
    m = np.array([[d[t,p]["pass_count"]/d[t,p]["n"] for p in POLICIES] for t in TAGS])
    fig, ax = plt.subplots(figsize=(8.6,4.8))
    im = ax.imshow(m,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    ax.set_yticks(range(len(TAGS)),[TAG_NAMES[t] for t in TAGS])
    ax.set_xticks(range(4),["Full 6/6","Early 4/8","Early 5/7","Late 4/8"])
    for i,t in enumerate(TAGS):
        for j,p in enumerate(POLICIES):
            r=d[t,p]
            ax.text(j,i,f'{r["pass_count"]}/{r["n"]}',ha='center',va='center',
                    color='white' if m[i,j]>.6 else '#122641',fontsize=14,weight='bold')
    ax.set_title('Exact visual-constraint accuracy · by task',weight='bold',fontsize=16,pad=16)
    fig.colorbar(im,ax=ax,label='AI visual review pass rate',pad=.02)
    fig.text(.12,.015,'30 distinct prompts, one seed per prompt · 120 generated images · 12 U-Net evaluations each',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,1])
    path=ROOT/"results/combined_results.png"
    fig.savefig(path,dpi=170)
    plt.close(fig)
    return path


def diagnostic_section():
    rows = read(ROOT/"diagnostic/scores.csv")
    summary = json.loads((ROOT/"diagnostic/summary.json").read_text())
    low = read(ROOT/"holdout/results/image_scores.csv")
    low_by = {(r["prompt_id"],r["policy"]):r for r in low}
    high_by = {(r["prompt_id"],r["policy"]):r for r in rows}
    pids = list(dict.fromkeys(r["prompt_id"] for r in rows))
    configs = [("Full · B12","full_6",False),("Early · B12","early_4of8",False),
               ("Full · B38","full_19",True),("Early · B38","early_13of25",True)]
    size = 300
    canvas = Image.new("RGB",(4*(size+12)+12,60+len(pids)*(size+50)),"white")
    draw=ImageDraw.Draw(canvas)
    from matplotlib.font_manager import findfont
    font=ImageFont.truetype(findfont("DejaVu Sans"),19)
    label=ImageFont.truetype(findfont("DejaVu Sans"),15)
    draw.text((12,3),"Higher budget diagnostic · same prompts and noise",font=font,fill="#142742")
    for j,(name,_,_) in enumerate(configs):
        draw.text((12+j*(size+12),32),name,font=label,fill="#142742")
    for i,pid in enumerate(pids):
        y=60+i*(size+50)
        draw.text((12,y),f"{pid}: {high_by[pid,'full_19']['prompt']}",font=label,fill="#142742")
        for j,(_,p,high) in enumerate(configs):
            item=high_by[pid,p] if high else low_by[pid,p]
            path=ROOT/"diagnostic"/item["image"] if high else ROOT/"holdout/outputs"/item["image"]
            x=12+j*(size+12)
            with Image.open(path) as im:
                canvas.paste(im.resize((size,size)),(x,y+22))
            passed=int(item["b38_pass"] if high else item["visual_pass"])
            draw.text((x,y+size+24),"PASS" if passed else "FAIL",font=label,
                      fill="#267452" if passed else "#ab3b3b")
    path=ROOT/"results/budget_diagnostic.jpg"
    canvas.save(path,quality=94)
    a,b=summary["full_19"],summary["early_13of25"]
    return f"""<h2>Higher-budget diagnostic (post-pilot)</h2>
<p>We reran all four disjoint holdout counting and position prompts with 38 U-Net evaluations: full CFG (19 guided steps) and early CFG (first 13 of 25 steps guided). These comparisons use the same prompts and initial noise as B=12.</p>
<table><thead><tr><th>Policy</th><th>12 evaluations</th><th>38 evaluations</th></tr></thead>
<tbody><tr><th>Full</th><td>{a['b12_pass']}/4</td><td>{a['b38_pass']}/4</td></tr><tr><th>Early</th><td>{b['b12_pass']}/4</td><td>{b['b38_pass']}/4</td></tr></tbody></table>
<p>Both schedules recover the cat-above-donut spatial requirement at B=38, but both still miss the table-right-of-oven request. For three persons the full CFG result passes at B=12 and fails at B=38. Increasing compute does not uniformly improve all semantic constraints in these four examples.</p>
<img class="chart" src="{img64(path,1600)}" alt="Same four prompts under 12 and 38 evaluation budgets">
<small>Eight additional generated images. This targeted post-pilot diagnostic is exploratory and not pooled into the 120-image B=12 results.</small>"""

def main():
    pilot = read(ROOT/"results/image_scores.csv")
    holdout = read(ROOT/"holdout/results/image_scores.csv")
    assert len(pilot)==72 and len(holdout)==48
    assert not ({r["prompt_id"] for r in pilot}&{r["prompt_id"] for r in holdout})
    for r in pilot+holdout:
        assert int(r["unet_evaluations"])==12
    combined=stats(pilot+holdout)
    with (ROOT/"results/combined_summary.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(combined[0]));w.writeheader();w.writerows(combined)
    comparisons = {name:paired(x) for name,x in [("pilot",pilot),("holdout",holdout),("combined",pilot+holdout)]}
    (ROOT/"results/paired_comparisons.json").write_text(json.dumps(comparisons,indent=2)+"\n")
    plot=make_plot(combined)
    router=json.loads((ROOT/"results/router.json").read_text())
    d={(r["tag"],r["policy"]):r for r in combined}
    metric_cards=''.join(f'<div class="card"><b>{d["all",p]["pass_count"]}/{d["all",p]["n"]}</b><span>{esc(DISPLAY[p])}</span></div>' for p in POLICIES)
    pair_table='<table><thead><tr><th>Compared with full CFG</th><th>Wins</th><th>Losses</th><th>Ties</th><th>Paired delta (percentage points)</th></tr></thead><tbody>'
    for p,r in comparisons["combined"].items():
        pair_table+=f'<tr><th>{esc(DISPLAY[p])}</th><td>{r["wins"]}</td><td>{r["losses"]}</td><td>{r["ties"]}</td><td>{r["delta"]*100:+.1f} [{r["ci"][0]*100:+.1f}, {r["ci"][1]*100:+.1f}]</td></tr>'
    pair_table+='</tbody></table>'
    refs = [
        ("Dynamic CFG via Online Feedback (ICLR 2026)","https://arxiv.org/html/2509.16131v2","Closest prior work: prompt-dependent scales and different capability-specific schedules."),
        ("DIFFSCHED (December 2026)","https://arxiv.org/abs/2612.14925","Adaptive regional denoising and semantic review for compositional generation."),
        ("Geometric Decomposition of Generative Feature Shift (2026)","https://arxiv.org/abs/2611.36791","Equal-window early/late comparison on SDXL, including object-category detection."),
        ("Distribution-Guided CFG (2026)","https://arxiv.org/abs/2607.19725v3","Time-dependent guidance strength budget across SD backbones."),
        ("How Much To Guide (2025)","https://arxiv.org/abs/2506.08351","Known Step AG early-window method."),
        ("Limited Interval Guidance (NeurIPS 2024)","https://arxiv.org/abs/2404.07724","Known interval-based guidance approach."),
        ("GenEval (2023)","https://arxiv.org/abs/2310.11513","Public six-task compositional benchmark; we reuse the prompts, not the official detector pipeline."),
        ("When to Guide (Group 8)","https://github.com/sauramt/when-to-guide/tree/316a118d2fe0771f58364e8ec454fdedc16c27db","Existing equal-denoiser-budget study on SD 1.5; our extension focuses on explicit composition requirements.")
    ]
    ref_html=''.join(f'<li><a href="{url}">{esc(title)}</a> — {esc(note)}</li>' for title,url,note in refs)
    diagnostic=diagnostic_section()
    title="Does Prompt Composition Change When to Guide?"
    content=f'''<!doctype html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>
*{{box-sizing:border-box}}body{{background:#f7f8fa;color:#15263b;font-family:Inter,-apple-system,BlinkMacSystemFont,Arial,sans-serif;margin:0;line-height:1.6}}main{{max-width:1100px;margin:auto;padding:42px 28px 70px}}header{{border-top:5px solid #275b87;padding:22px 0;border-bottom:1px solid #d9e1e7}}h1{{font-size:clamp(30px,5vw,48px);line-height:1.13;letter-spacing:-1.4px;margin:0 0 12px;max-width:900px}}h2{{font-size:25px;line-height:1.2;margin:38px 0 14px;letter-spacing:-.6px}}h3{{margin-top:32px}}p{{margin:10px 0 14px}}.sub{{font-size:17px;color:#50657b}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}}.card{{padding:16px;border:1px solid #d9e1e7;background:#fff;border-radius:10px;display:flex;flex-direction:column}}.card b{{font-size:30px;color:#275b87}}.card span{{font-size:13px}}.note{{padding:14px 18px;border-left:4px solid #275b87;background:#eaf0f6;margin:18px 0}}table{{width:100%;border-collapse:collapse;font-size:14px;background:#fff;margin:16px 0 22px}}th,td{{padding:9px 10px;border-bottom:1px solid #e1e7ee;text-align:center}}th:first-child{{text-align:left}}thead{{background:#e2ebf2}}tr.total{{font-weight:bold;background:#eef3f7}}small{{color:#607288;display:block;font-size:12px}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}figure{{margin:0;background:#fff;border:1px solid #e0e5ea;border-radius:7px;overflow:hidden}}figure img{{width:100%;display:block;aspect-ratio:1;object-fit:cover}}figcaption{{padding:9px;font-size:13px;font-weight:600}}figcaption small{{font-weight:400;line-height:1.4;margin-top:5px}}.pass,.fail{{display:block;font-size:12px;font-weight:700;margin-top:4px}}.pass{{color:#267452}}.fail{{color:#ab3b3b}}.prompt{{font-weight:600;margin-top:21px}}.prompt small{{display:inline;margin-left:8px}}.chart{{max-width:100%;height:auto;border:1px solid #d9e1e7;background:#fff;border-radius:8px}}a{{color:#275b87}}details>summary{{cursor:pointer;font-weight:650;color:#275b87;padding:12px 0}}@media(max-width:700px){{main{{padding:26px 15px 45px}}.cards,.grid{{grid-template-columns:repeat(2,1fr)}}table{{font-size:11px}}td,th{{padding:7px 4px}}}}
</style></head><body><main>
<header><h1>{title}</h1><p class="sub">Research proposal and preliminary results · Generative AI for Image Synthesis · 21 December 2026</p>
<p>Equal-denoiser-budget classifier-free guidance on compositional text-to-image tasks with Stable Diffusion 1.5</p></header>
<h2>What we tested</h2><p>Does the timing of standard global classifier-free guidance have different effects for object presence, counting, attributes and spatial relations? We compare four schedules on the same input noise at exactly 12 U-Net evaluations per image. A task-conditioned scheduling lookup is fitted on the calibration set and evaluated on disjoint prompts; it adds no denoiser calls.</p>
<div class="cards">{metric_cards}</div>
<small>Combined descriptive results, exact visual constraints passed (30 prompts per policy). Single AI visual reviewer with randomized policy labels, not official GenEval scores.</small>
<div class="note">The fitted task lookup selected the same universal policy for every task ({esc(DISPLAY[router["universal"]])}). It therefore cannot claim an adaptive improvement. The purpose of this pilot is to identify where and how an adaptive rule might help after a larger experiment.</div>
<h2>Experimental design</h2>
<table><thead><tr><th>Policy</th><th>Denoising steps</th><th>Guided steps</th><th>U-Net evaluations</th></tr></thead><tbody>
<tr><th>Full CFG</th><td>6</td><td>6</td><td>12</td></tr>
<tr><th>Early 4/8</th><td>8</td><td>First 4</td><td>12</td></tr>
<tr><th>Early 5/7</th><td>7</td><td>First 5</td><td>12</td></tr>
<tr><th>Late 4/8</th><td>8</td><td>Last 4</td><td>12</td></tr></tbody></table>
<p>SD 1.5 pinned checkpoint, DDIM (eta=0), 512×512, CFG weight 11 on guided steps and 1 otherwise, same CPU-generated noise within each prompt. Randomly selected GenEval prompts: 18 calibration (three per tag) and 12 independent holdout (two per tag). All 120 B=12 images were generated locally on Apple M4 Pro with PyTorch MPS. No model training. All results, prompt selection, generation seeds, policy masks, code and annotations are versioned in the repository.</p>
<h2>Results</h2>
<img class="chart" src="data:image/png;base64,{base64.b64encode(plot.read_bytes()).decode()}" alt="Combined task accuracy heatmap">
<h3>Calibration (18 prompts)</h3>{table_html(stats(pilot))}
<h3>Disjoint holdout (12 prompts)</h3>{table_html(stats(holdout))}
<h3>Combined paired contrasts (descriptive)</h3>{pair_table}
<small>10,000 paired bootstrap resamples over prompts; percentile interval. Combined statistics are exploratory, including calibration data.</small>
<h3>Independent object-detector proxy</h3>{table_html(combined,detector=True)}
<p>SSDLite320 MobileNetV3 (COCO weights), score threshold 0.40, checks presence, count and relative boxes. Color tasks are excluded from this detector metric. The visual review is separate, and disagreements are retained. Neither the proxy nor the single AI visual-review pass rate is the official GenEval score.</p>
{diagnostic}
<h2>Research value and prior work</h2><ul>{ref_html}</ul>
<p>The defensible contribution is a strict low-compute, training-free comparison of ordinary global CFG windows by compositional skill, and an inexpensive task-conditioned schedule selection experiment. Prompt-dependent guidance itself has already been studied.</p>
<h2>Limitations and next experiment</h2><ul><li>Only five distinct prompts per task, one noise seed each. SD 1.5 at six to eight steps often fails difficult constraints. Report this floor effect, not a universal ranking.</li><li>Different task groups contain different object combinations; category-wise observations do not prove that complexity causes the difference.</li><li>Expand to at least 100 prompts per tag and several seeds, match objects across progressively more difficult prompts, and test budgets 12, 20 and 38 with DDIM/DPM-Solver++. Apply the official GenEval evaluation and independently blinded human checks.</li><li>Fit schedule and weights only on validation prompts. Test the fitted task lookup against the best universal schedule on held-out object combinations. Keep any classifier or routing cost in the budget.</li></ul>
<h2>Complete visual gallery</h2><p>Every generated image is available for review. The order here is unblinded after the initial visual ratings were recorded. Individual judgments are exploratory and reviewable.</p>
<details open><summary>Calibration images — 72 generated</summary>{gallery(pilot,ROOT)}</details>
<details><summary>Holdout images — 48 generated</summary>{gallery(holdout,ROOT/"holdout")}</details>
</main></body></html>'''
    (ROOT/"Research_Proposal.html").write_text(content,encoding="utf8")
    print(json.dumps({"combined":combined,"paired":comparisons,"router":router},indent=2))


if __name__ == "__main__":
    main()
