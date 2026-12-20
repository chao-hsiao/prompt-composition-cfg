"""Paired, low-budget SD1.5 CFG schedule pilot on a fixed GenEval subset."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parent
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REV = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
POLICIES = {
    "full_6": [True] * 6,
    "early_4of8": [True] * 4 + [False] * 4,
    "early_5of7": [True] * 5 + [False] * 2,
    "late_4of8": [False] * 4 + [True] * 4,
}
GAMMA = 11.0
BUDGET = 12


def get_seed(prompt_id, replicate):
    return 20261221 + 1000 * replicate + prompt_id


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class Generator:
    def __init__(self, device):
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type in ("mps", "cuda") else torch.float32
        common = dict(revision=REV, local_files_only=True)
        self.tokenizer = CLIPTokenizer.from_pretrained(MODEL, subfolder="tokenizer", **common)
        self.encoder = CLIPTextModel.from_pretrained(
            MODEL, subfolder="text_encoder", variant="fp16", torch_dtype=self.dtype, **common
        ).eval().to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(
            MODEL, subfolder="unet", variant="fp16", torch_dtype=self.dtype, **common
        ).eval().to(self.device)
        self.vae = AutoencoderKL.from_pretrained(
            MODEL, subfolder="vae", variant="fp16", torch_dtype=torch.float32, **common
        ).eval().to(self.device)
        self.scheduler_config = DDIMScheduler.from_pretrained(MODEL, subfolder="scheduler", **common).config
        self.empty = self.encode([""])

    @torch.inference_mode()
    def encode(self, texts):
        tokens = self.tokenizer(
            texts, padding="max_length", truncation=True,
            max_length=self.tokenizer.model_max_length, return_tensors="pt",
        ).input_ids.to(self.device)
        return self.encoder(tokens)[0]

    @torch.inference_mode()
    def generate(self, prompts, seeds, policy, expected_budget=BUDGET):
        steps = len(policy)
        scheduler = DDIMScheduler.from_config(self.scheduler_config)
        scheduler.set_timesteps(steps)
        embeddings = self.encode(prompts)
        noise = torch.stack([
            torch.randn((4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed))
            for seed in seeds
        ]).to(self.device)
        x = noise * scheduler.init_noise_sigma
        cost = 0
        synchronize(self.device)
        started = time.perf_counter()
        for t, use_cfg in zip(scheduler.timesteps, policy):
            inp = torch.cat((x, x)) if use_cfg else x
            cond = torch.cat((embeddings, self.empty.expand(len(x), -1, -1))) if use_cfg else embeddings
            inp = scheduler.scale_model_input(inp, t).to(self.dtype)
            prediction = self.unet(inp, t.to(self.device), encoder_hidden_states=cond).sample.float()
            cost += len(inp) // len(x)
            if use_cfg:
                ey, e0 = prediction.chunk(2)
                prediction = e0 + GAMMA * (ey - e0)
            x = scheduler.step(prediction, t, x, eta=0.0).prev_sample
        assert cost == expected_budget, (cost, policy)
        decoded = self.vae.decode(x / self.vae.config.scaling_factor).sample
        images = ((decoded.float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
        synchronize(self.device)
        seconds = time.perf_counter() - started
        return [Image.fromarray(a) for a in images.permute(0, 2, 3, 1).cpu().numpy()], seconds, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicate", type=int, action="append", default=None)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", choices=["pilot", "holdout"], default="pilot")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    base = ROOT if args.split == "pilot" else ROOT / "holdout"
    prompt_file = ROOT / ("prompts.json" if args.split == "pilot" else "holdout_prompts.json")
    prompts = json.loads(prompt_file.read_text())
    # Interleave tasks so interrupted runs still include every category.
    prompts.sort(key=lambda row: (row["prompt_id"] % 3, row["tag"], row["prompt_id"]))
    if args.limit:
        prompts = prompts[:args.limit]
    replicates = args.replicate if args.replicate is not None else [0]
    jobs = [(r, rep) for rep in replicates for r in prompts]
    out = base / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(model=MODEL, revision=REV, gamma=GAMMA, budget=BUDGET, resolution=512,
                    scheduler="DDIM eta=0", policies=POLICIES, torch=torch.__version__,
                    device=args.device, platform=platform.platform(), batch=args.batch,
                    seed_formula="20261221 + 1000*replicate + prompt_id")
    (out / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
    model = Generator(args.device)
    journal = out / "generation.csv"
    exists = journal.exists()
    with journal.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "prompt_id", "tag", "prompt", "replicate", "seed", "policy", "steps",
            "guidance_steps", "unet_evaluations", "batch_size", "seconds_per_image", "image",
        ])
        if not exists:
            writer.writeheader()
        # Iterate matched prompt batches, completing all schedules before the next batch.
        for start in range(0, len(jobs), args.batch):
            chunk = jobs[start:start + args.batch]
            for name, policy in POLICIES.items():
                pending = [(row, rep) for row, rep in chunk if not
                           (out / f'{row["prompt_id"]:03d}_r{rep}_{name}.png').exists()]
                if not pending:
                    continue
                seeds = [get_seed(row["prompt_id"], rep) for row, rep in pending]
                images, elapsed, cost = model.generate([row["prompt"] for row, _ in pending], seeds, policy)
                for (row, rep), seed, image in zip(pending, seeds, images):
                    filename = f'{row["prompt_id"]:03d}_r{rep}_{name}.png'
                    image.save(out / filename)
                    writer.writerow(dict(prompt_id=row["prompt_id"], tag=row["tag"], prompt=row["prompt"],
                                         replicate=rep, seed=seed, policy=name, steps=len(policy),
                                         guidance_steps=sum(policy), unet_evaluations=cost, batch_size=len(pending),
                                         seconds_per_image=round(elapsed / len(pending), 3), image=filename))
                    stream.flush()
                    print(filename, f"{elapsed/len(pending):.2f}s", flush=True)


if __name__ == "__main__":
    main()
