import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMultipleChoice, AutoModelForSequenceClassification, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE = Path(__file__).resolve().parent
SOM_DIR = BASE / "results" / "som" / "epoch-5" / "model"
NLI_NAME = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
OUT = BASE / "results" / "baselines"
MAX_LEN = 512
PAIRS_PER_PASS = 128
TIMED_TEXTS = 100

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
gpu_name = torch.cuda.get_device_name(0)
print("device:", gpu_name, "| precision:", amp_dtype)

opt = json.loads((BASE / "choices" / "options.json").read_text(encoding="utf-8"))
test = pd.read_parquet(BASE / "sets" / "test.parquet").reset_index(drop=True)
q2_val = pd.read_parquet(BASE / "choices" / "q2_val.parquet").reset_index(drop=True)
q1_ids = opt["trained"] + opt["untrained"] + ["none"]
q1_options = [opt["cards"][t] for t in q1_ids[:-1]] + [opt["none"]]
q1_run_time = q1_options[:len(opt["trained"])] + [opt["none"]]
print(f"test texts {len(test)} | validation texts {len(q2_val)} | Q1 options {len(q1_options)} (run time {len(q1_run_time)})")

# NLI DeBERTa: entailment logit of each (text, statement) pair
nli_tok = AutoTokenizer.from_pretrained(NLI_NAME)
nli = AutoModelForSequenceClassification.from_pretrained(NLI_NAME).to(device).eval()
ENTAIL = [i for i, label in nli.config.id2label.items() if label.lower() == "entailment"][0]
print("NLI labels:", nli.config.id2label, "| entailment index:", ENTAIL)


@torch.no_grad()
def nli_scores(texts, statements, per_pass=PAIRS_PER_PASS):
    premises = [t for t in texts for _ in statements]
    hypotheses = [h for _ in texts for h in statements]
    out = []
    for s in range(0, len(premises), per_pass):
        enc = nli_tok(premises[s:s + per_pass], hypotheses[s:s + per_pass], truncation="only_first",
                      max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=amp_dtype):
            out.append(nli(**enc).logits[:, ENTAIL].float().cpu().numpy())
    return np.concatenate(out).reshape(len(texts), len(statements))


t0 = time.time()
q1 = nli_scores(test["text"].tolist(), q1_options)
q2 = nli_scores(test["text"].tolist(), opt["q2"])
val_q2 = nli_scores(q2_val["text"].tolist(), opt["q2"])
print(f"NLI scored {len(test)} test and {len(q2_val)} validation texts in {(time.time() - t0) / 60:.1f} min", flush=True)

(OUT / "nli").mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / "nli" / "nli_scores.npz", q1=q1, q2=q2, val_q2=val_q2)
(OUT / "nli" / "nli_option_ids.json").write_text(json.dumps({"q1": q1_ids, "q2": opt["q2"]}, indent=2))
test[["row_id"]].to_csv(OUT / "nli" / "test_rows.csv", index=False)
q2_val[["row_id"]].to_csv(OUT / "nli" / "val_rows.csv", index=False)


# speed: one text at a time, both answers (fallacy or not, then the type among the run-time options)
def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


sample = test.sample(TIMED_TEXTS, random_state=42)["text"].tolist()
warm_up = q2_val["text"].iloc[:3].tolist()


def per_text_ms(answer):
    for t in warm_up:
        answer(t)
    return [timed(lambda t=t: answer(t)) for t in sample]


nli_ms = per_text_ms(lambda t: (nli_scores([t], opt["q2"]), nli_scores([t], q1_run_time)))
del nli
torch.cuda.empty_cache()

som_tok = AutoTokenizer.from_pretrained(SOM_DIR)
som = AutoModelForMultipleChoice.from_pretrained(SOM_DIR).to(device).eval()


@torch.no_grad()
def som_scores(text, options):
    enc = som_tok([text] * len(options), options, truncation="only_first", max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
    enc = {k: v.view(1, len(options), -1).to(device) for k, v in enc.items()}
    with torch.autocast("cuda", dtype=amp_dtype):
        return som(**enc).logits.float().cpu().numpy()


som_ms = per_text_ms(lambda t: (som_scores(t, opt["q2"]), som_scores(t, q1_run_time)))

speed = {"device": gpu_name, "precision": str(amp_dtype), "texts": len(sample),
         "median_words": float(np.median([len(t.split()) for t in sample])),
         "som": {"median_ms": float(np.median(som_ms)), "p95_ms": float(np.percentile(som_ms, 95))},
         "nli": {"median_ms": float(np.median(nli_ms)), "p95_ms": float(np.percentile(nli_ms, 95))}}
(OUT / "speed_a100.json").write_text(json.dumps(speed, indent=2))
for name in ["som", "nli"]:
    print(f"{name}: both answers per text, median {speed[name]['median_ms']:.0f} ms, 95% under {speed[name]['p95_ms']:.0f} ms")
print(f"saved to {OUT}")