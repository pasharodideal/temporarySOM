import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMultipleChoice, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "results" / "som" / "epoch-5" / "model"
OUT = BASE / "results" / "som" / "test"
MAX_LEN = 512
TEXTS_PER_PASS = 2
TIMED_TEXTS = 100

gpu = torch.cuda.is_available()
device = torch.device("cuda" if gpu else "cpu")
amp_dtype = torch.bfloat16 if gpu and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
print("device:", torch.cuda.get_device_name(0) if gpu else "cpu")

# data and options
opt = json.loads((BASE / "choices" / "options.json").read_text(encoding="utf-8"))
test = pd.read_parquet(BASE / "sets" / "test.parquet").reset_index(drop=True)
q1_ids = opt["trained"] + opt["untrained"] + ["none"]
q1_options = [opt["cards"][t] for t in q1_ids[:-1]] + [opt["none"]]
q1_run_time = [q1_options[i] for i in range(len(opt["trained"]))] + [opt["none"]]
print(f"test texts {len(test):,} | Q1 options {len(q1_options)} (trained {len(opt['trained'])}, untrained {len(opt['untrained'])}, none)")
print(test["source"].value_counts().to_string())

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForMultipleChoice.from_pretrained(MODEL_DIR).to(device).eval()


def encode(texts, options):
    first = [t for t in texts for _ in options]
    second = [o for _ in texts for o in options]
    enc = tok(first, second, truncation="only_first", max_length=MAX_LEN, padding=True, return_tensors="pt")
    return {k: v.view(len(texts), len(options), -1).to(device) for k, v in enc.items()}


@torch.no_grad()
def scores_for(texts, options, per_pass):
    out = []
    for s in range(0, len(texts), per_pass):
        chunk = texts[s:s + per_pass]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=gpu):
            out.append(model(**encode(chunk, options)).logits.float().cpu().numpy())
    return np.concatenate(out)


# scores for every test text
texts = test["text"].tolist()
t0 = time.time()
s1 = scores_for(texts, q1_options, TEXTS_PER_PASS)
s2 = scores_for(texts, opt["q2"], 32)
s3 = scores_for(texts, opt["q3"], 32)
batch_min = (time.time() - t0) / 60
print(f"scored all test texts in {batch_min:.1f} min", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / "test_scores.npz", q1=s1, q2=s2, q3=s3)
(OUT / "test_option_ids.json").write_text(json.dumps({"q1": q1_ids, "q2": opt["q2"], "q3": opt["q3"]}, indent=2))
test[["row_id", "source"]].to_csv(OUT / "test_rows.csv", index=False)


# speed: one text at a time, as in the plugin (Q1 with the run-time options, then Q2)
def timed(fn):
    if gpu:
        torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    if gpu:
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


sample = test.sample(min(TIMED_TEXTS, len(test)), random_state=42)["text"].tolist()
scores_for(sample[:3], q1_run_time, 1)
q1_ms = [timed(lambda t=t: scores_for([t], q1_run_time, 1)) for t in sample]
q2_ms = [timed(lambda t=t: scores_for([t], opt["q2"], 1)) for t in sample]
words = [len(t.split()) for t in sample]
speed = {"device": torch.cuda.get_device_name(0) if gpu else "cpu", "texts": len(sample),
         "median_words": float(np.median(words)),
         "q1_median_ms": float(np.median(q1_ms)), "q1_p95_ms": float(np.percentile(q1_ms, 95)),
         "q2_median_ms": float(np.median(q2_ms)), "q2_p95_ms": float(np.percentile(q2_ms, 95)),
         "batch_minutes_all_test": batch_min}
(OUT / "speed.json").write_text(json.dumps(speed, indent=2))
print(f"one text at a time ({len(sample)} texts, median {np.median(words):.0f} words): "
      f"Q1 ({len(q1_run_time)} options) median {speed['q1_median_ms']:.0f} ms, 95% under {speed['q1_p95_ms']:.0f} ms | "
      f"Q2 median {speed['q2_median_ms']:.0f} ms, 95% under {speed['q2_p95_ms']:.0f} ms")
print(f"saved to {OUT}:", ", ".join(sorted(p.name for p in OUT.iterdir())))