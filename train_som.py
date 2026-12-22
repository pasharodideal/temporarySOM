import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForMultipleChoice, AutoTokenizer, get_linear_schedule_with_warmup

os.environ["TOKENIZERS_PARALLELISM"] = "false"

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true")
parser.add_argument("--micro", type=int, default=8)
parser.add_argument("--accum", type=int, default=4)
args = parser.parse_args()

BASE = Path(__file__).resolve().parent
CHOICES = BASE / "choices"
RESULTS = BASE / "results" / ("test" if args.test else "som")
MODEL = "microsoft/deberta-v3-base"
MAX_LEN = 512
EPOCHS = 1 if args.test else 5
LR, WARMUP, WEIGHT_DECAY, CLIP = 2e-5, 0.06, 0.01, 1.0
SEED = 42
EVAL_TEXTS = 4

torch.manual_seed(SEED)
start = time.time()
gpu = torch.cuda.is_available()
device = torch.device("cuda" if gpu else "cpu")
bf16 = gpu and torch.cuda.get_device_capability()[0] >= 8
amp_dtype = torch.bfloat16 if bf16 else torch.float16
print("device:", torch.cuda.get_device_name(0) if gpu else "cpu",
      "| precision:", ("bf16" if bf16 else "fp16") if gpu else "fp32")

# data
opt = json.loads((CHOICES / "options.json").read_text(encoding="utf-8"))
names = ["q1_train", "q2_train", "q3_train", "q1_val", "q2_val", "q3_val"]
tables = {n: pd.read_parquet(CHOICES / f"{n}.parquet") for n in names}
if args.test:
    tables = {n: df.sample(min(len(df), 256 if "train" in n else 64), random_state=SEED).reset_index(drop=True)
              for n, df in tables.items()}
for col in ["hard_pool", "exclude"]:
    tables["q1_train"][col] = tables["q1_train"][col].apply(list)
tables["q1_val"]["correct"] = tables["q1_val"]["correct"].apply(list)
for n in names:
    print(f"{n:<9} {len(tables[n]):>6,} rows")

FREQ, RARE = opt["frequent"], opt["rare"]
FREQ_SET = set(FREQ)
VAL_IDS = opt["trained"] + ["none"]
VAL_OPTIONS = [opt["cards"][t] for t in opt["trained"]] + [opt["none"]]


# options for one training example
def draw_q1(r, rng):
    excluded = set(r["exclude"])
    if r["correct"] == "none":
        correct, want = opt["none"], {"frequent": 4, "rare": 3}
    else:
        t, alias = r["correct"], r["alias"]
        use_alias = isinstance(alias, str) and rng.random() < 0.5
        correct = opt["alias_cards"][f"{t}|{alias}"] if use_alias else opt["cards"][t]
        want = {"frequent": 3, "rare": 3}
    wrong = []
    pool = [h for h in r["hard_pool"] if h not in excluded]
    if pool:
        h = pool[rng.integers(len(pool))]
        wrong.append(h)
        excluded.add(h)
        want["frequent" if h in FREQ_SET else "rare"] -= 1
    for group, members in [("frequent", FREQ), ("rare", RARE)]:
        candidates = [t for t in members if t not in excluded]
        wrong += list(rng.choice(candidates, min(want[group], len(candidates)), replace=False))
    options = [correct] + [opt["cards"][t] for t in wrong]
    if r["correct"] != "none":
        options.append(opt["none"])
    order = rng.permutation(len(options))
    return [options[i] for i in order], int(np.flatnonzero(order == 0)[0])


def draw_two(r, choices, rng):
    order = rng.permutation(len(choices))
    options = [choices[i] for i in order]
    return options, options.index(r["correct"])


def draw(q, r, rng):
    if q == "Q1":
        return draw_q1(r, rng)
    return draw_two(r, opt["q2"] if q == "Q2" else opt["q3"], rng)


# one question per batch, batch order shuffled, new draw every epoch
def make_batches(epoch):
    rng = np.random.default_rng(SEED + epoch)
    batches = []
    for q in ["Q1", "Q2", "Q3"]:
        idx = rng.permutation(len(tables[f"{q.lower()}_train"]))
        batches += [(q, idx[s:s + args.micro]) for s in range(0, len(idx), args.micro)]
    return [batches[i] for i in rng.permutation(len(batches))], rng


tok = AutoTokenizer.from_pretrained(MODEL)


def encode(texts, options_per_text):
    n = len(options_per_text[0])
    first = [t for t, opts in zip(texts, options_per_text) for _ in opts]
    second = [o for opts in options_per_text for o in opts]
    enc = tok(first, second, truncation="only_first", max_length=MAX_LEN, padding=True, return_tensors="pt")
    return {k: v.view(len(texts), n, -1).to(device) for k, v in enc.items()}


# model and optimiser
model = AutoModelForMultipleChoice.from_pretrained(MODEL).to(device)
no_decay = ("bias", "LayerNorm.weight")
optimizer = torch.optim.AdamW([
    {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": WEIGHT_DECAY},
    {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
], lr=LR)
batches_per_epoch = len(make_batches(1)[0])
updates = EPOCHS * math.ceil(batches_per_epoch / args.accum)
scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP * updates), updates)
scaler = torch.amp.GradScaler("cuda", enabled=gpu and not bf16)
print(f"batches per epoch {batches_per_epoch:,} | optimiser updates {updates:,} | warm-up {int(WARMUP * updates):,}")


# validation in the run-time format
@torch.no_grad()
def scores_for(texts, options, per_pass):
    out = []
    for s in range(0, len(texts), per_pass):
        chunk = texts[s:s + per_pass]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=gpu):
            out.append(model(**encode(chunk, [options] * len(chunk))).logits.float().cpu().numpy())
    return np.concatenate(out)


def evaluate():
    model.eval()
    s1 = scores_for(tables["q1_val"]["text"].tolist(), VAL_OPTIONS, EVAL_TEXTS)
    s2 = scores_for(tables["q2_val"]["text"].tolist(), opt["q2"], 32)
    s3 = scores_for(tables["q3_val"]["text"].tolist(), opt["q3"], 32)
    model.train()
    return s1, s2, s3


def metrics(s1, s2, s3):
    q1 = tables["q1_val"]
    picked = [VAL_IDS[i] for i in s1.argmax(1)]
    right = np.array([p in c for p, c in zip(picked, q1["correct"])])
    acc = {}
    for g in ["frequent", "rare", "none"]:
        m = (q1["group"] == g).to_numpy()
        acc[g] = float(right[m].mean()) if m.any() else float("nan")
    q1_balanced = float(np.nanmean(list(acc.values())))
    y2 = (tables["q2_val"]["correct"] == opt["q2"][0]).to_numpy()
    y3 = (tables["q3_val"]["correct"] == opt["q3"][0]).to_numpy()
    q2_f1 = float(f1_score(y2, s2.argmax(1) == 0, zero_division=0))
    q3_f1 = float(f1_score(y3, s3.argmax(1) == 0, zero_division=0))
    return {"q1_frequent": acc["frequent"], "q1_rare": acc["rare"], "q1_none": acc["none"],
            "q1_balanced": q1_balanced, "q2_f1": q2_f1, "q3_f1": q3_f1, "score": (q1_balanced + q2_f1) / 2}


# training
RESULTS.mkdir(parents=True, exist_ok=True)
(RESULTS / "val_option_ids.json").write_text(json.dumps({"q1": VAL_IDS, "q2": opt["q2"], "q3": opt["q3"]}, indent=2))
log = []
model.train()
for epoch in range(1, EPOCHS + 1):
    batches, rng = make_batches(epoch)
    optimizer.zero_grad()
    t0, running = time.time(), []
    for b, (q, idx) in enumerate(batches, 1):
        rows = tables[f"{q.lower()}_train"].iloc[idx]
        drawn = [draw(q, r, rng) for _, r in rows.iterrows()]
        inputs = encode(rows["text"].tolist(), [d[0] for d in drawn])
        labels = torch.tensor([d[1] for d in drawn], device=device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=gpu):
            logits = model(**inputs).logits
        loss = torch.nn.functional.cross_entropy(logits.float(), labels)
        scaler.scale(loss / args.accum).backward()
        running.append(loss.item())
        if b % args.accum == 0 or b == len(batches):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
        if b % 200 == 0 or b == len(batches):
            mins = (time.time() - t0) / 60
            mem = torch.cuda.max_memory_allocated() / 1e9 if gpu else 0
            print(f"epoch {epoch} | batch {b:,}/{len(batches):,} | loss {np.mean(running[-200:]):.3f} | "
                  f"{mins:.1f} min, about {mins / b * (len(batches) - b):.0f} min left | GPU memory {mem:.1f} GB", flush=True)

    t1 = time.time()
    s1, s2, s3 = evaluate()
    m = metrics(s1, s2, s3)
    log.append({"epoch": epoch, **m, "train_loss": float(np.mean(running)),
                "train_min": (t1 - t0) / 60, "val_min": (time.time() - t1) / 60})
    epoch_dir = RESULTS / f"epoch-{epoch}"
    model.save_pretrained(epoch_dir / "model")
    tok.save_pretrained(epoch_dir / "model")
    np.savez_compressed(epoch_dir / "val_scores.npz", q1=s1, q2=s2, q3=s3)
    (RESULTS / "log.json").write_text(json.dumps(log, indent=2))
    print(f"\nepoch {epoch} | score {m['score']:.3f} | Q1 balanced {m['q1_balanced']:.3f} "
          f"(frequent {m['q1_frequent']:.3f}, rare {m['q1_rare']:.3f}, none {m['q1_none']:.3f}) | "
          f"Q2 F1 {m['q2_f1']:.3f} | Q3 F1 {m['q3_f1']:.3f} | train loss {log[-1]['train_loss']:.3f}\n", flush=True)

# summary
best = max(log, key=lambda h: h["score"])
print("epoch | score | Q1 bal | freq | rare | none | Q2 F1 | Q3 F1")
for h in log:
    print(f"{h['epoch']:>5} | {h['score']:.3f} | {h['q1_balanced']:.3f} | {h['q1_frequent']:.3f} | "
          f"{h['q1_rare']:.3f} | {h['q1_none']:.3f} | {h['q2_f1']:.3f} | {h['q3_f1']:.3f}")
print(f"\nbest epoch: {best['epoch']} | saved to {RESULTS} ({(time.time() - start) / 60:.1f} min)")