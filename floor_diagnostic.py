"""Exploratory B=38 counting/position diagnostic on fixed holdout prompts."""
import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"diagnostic"
WINDOWS = {"full_19":[True]*19,"early_13of25":[True]*13+[False]*12}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def run():
    import torch
    from experiment import Generator, get_seed

    OUT.mkdir(exist_ok=True)
    prompts = [r for r in json.loads((ROOT/"holdout_prompts.json").read_text())
               if r["tag"] in ("counting","position")]
    journal = OUT/"generation.csv"
    done = {(r["prompt_id"],r["policy"]) for r in read(journal)} if journal.exists() else set()
    model = Generator("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    with journal.open("a",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=["prompt_id","tag","prompt","policy","seed","budget","seconds","image"])
        if not done:w.writeheader()
        for r in prompts:
            for p,pattern in WINDOWS.items():
                pid=r["prompt_id"]
                if (str(pid),p) in done:continue
                seed=get_seed(pid,0)
                images,elapsed,cost=model.generate([r["prompt"]],[seed],pattern,expected_budget=38)
                filename=f"{pid:03d}_{p}.png"
                images[0].save(OUT/filename)
                w.writerow(dict(prompt_id=pid,tag=r["tag"],prompt=r["prompt"],policy=p,seed=seed,
                                budget=cost,seconds=round(elapsed,3),image=filename))
                stream.flush();print(filename,f"{elapsed:.2f}s",flush=True)


def sheet():
    rows=read(OUT/"generation.csv")
    prompts=list(dict.fromkeys(r["prompt_id"] for r in rows))
    key=[]
    from matplotlib.font_manager import findfont
    fontfile=findfont("DejaVu Sans") if not Path("/System/Library/Fonts/Supplemental/Arial.ttf").exists() else "/System/Library/Fonts/Supplemental/Arial.ttf"
    font=ImageFont.truetype(fontfile,20)
    label=ImageFont.truetype(fontfile,16)
    width=2*400+36
    canvas=Image.new("RGB",(width,len(prompts)*458+28),"white")
    draw=ImageDraw.Draw(canvas)
    draw.text((12,4),"B=38 exploratory diagnostic | exact requested constraints",font=label,fill="#142742")
    for i,pid in enumerate(prompts):
        matching=[r for r in rows if r["prompt_id"]==pid]
        random.Random(73110+int(pid)).shuffle(matching)
        y=28+458*i
        draw.text((12,y),f"{pid}: {matching[0]['prompt']}",font=font,fill="#142742")
        for j,r in enumerate(matching):
            x=12+412*j
            with Image.open(OUT/r["image"]) as img:
                canvas.paste(img.resize((400,400)),(x,y+28))
            letter=chr(65+j)
            draw.text((x,y+430),f"{pid}-{letter}",font=label,fill="#142742")
            key.append(r|{"label":letter})
    canvas.save(OUT/"blind.jpg",quality=95)
    with (OUT/"key.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(key[0]));w.writeheader();w.writerows(key)


def summarize():
    key=read(OUT/"key.csv")
    ratings={(r["prompt_id"],r["label"]):r for r in read(OUT/"visual_ratings.csv")}
    assert len(key)==len(ratings)==8
    low=read(ROOT/"holdout/results/image_scores.csv")
    base={(r["prompt_id"],r["policy"]):int(r["visual_pass"]) for r in low}
    rows=[]
    for r in key:
        label=ratings[r["prompt_id"],r["label"]]
        matched={"full_19":"full_6","early_13of25":"early_4of8"}[r["policy"]]
        rows.append(r|{"b12_pass":base[r["prompt_id"],matched],"b38_pass":int(label["passed"]),"note":label["note"]})
    with (OUT/"scores.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={p:{"n":sum(r["policy"]==p for r in rows),"b12_pass":sum(r["b12_pass"] for r in rows if r["policy"]==p),
               "b38_pass":sum(r["b38_pass"] for r in rows if r["policy"]==p)} for p in WINDOWS}
    (OUT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("step",choices=["run","sheet","summarize"])
    {"run":run,"sheet":sheet,"summarize":summarize}[p.parse_args().step]()
