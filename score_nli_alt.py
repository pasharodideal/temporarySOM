import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE = Path(__file__).resolve().parent
NLI_NAME = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
OUT = BASE / "results" / "baselines" / "nli"
MAX_LEN = 512
PAIRS_PER_PASS = 256
SHORT_TEMPLATE = "This text commits the fallacy of {}."
SHORT_Q2 = ["This argument contains a logical fallacy.", "This argument is logically sound."]

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
print("device:", torch.cuda.get_device_name(0), "| precision:", amp_dtype)

opt = json.loads((BASE / "choices" / "options.json").read_text(encoding="utf-8"))
short = json.loads((OUT / "short_labels.json").read_text(encoding="utf-8"))
test = pd.read_parquet(BASE / "sets" / "test.parquet").reset_index(drop=True)
q1_val = pd.read_parquet(BASE / "choices" / "q1_val.parquet").reset_index(drop=True)
q2_val = pd.read_parquet(BASE / "choices" / "q2_val.parquet").reset_index(drop=True)

cards_all = opt["trained"] + opt["untrained"]
long_trained = [opt["cards"][t] for t in opt["trained"]]
short_all = [SHORT_TEMPLATE.format(short[t]) for t in cards_all]
short_trained = short_all[:len(opt["trained"])]
print("short wording, e.g.:", short_all[0], "|", short_all[24])
print(f"validation: Q1 {len(q1_val)} texts, Q2 {len(q2_val)} texts | test {len(test)} texts")

tok = AutoTokenizer.from_pretrained(NLI_NAME)
nli = AutoModelForSequenceClassification.from_pretrained(NLI_NAME).to(device).eval()
ENTAIL = [i for i, label in nli.config.id2label.items() if label.lower() == "entailment"][0]


@torch.no_grad()
def nli_scores(texts, statements, per_pass=PAIRS_PER_PASS):
    premises = [t for t in texts for _ in statements]
    hypotheses = [h for _ in texts for h in statements]
    out = []
    for s in range(0, len(premises), per_pass):
        enc = tok(premises[s:s + per_pass], hypotheses[s:s + per_pass], truncation="only_first",
                  max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=amp_dtype):
            out.append(nli(**enc).logits[:, ENTAIL].float().cpu().numpy())
    return np.concatenate(out).reshape(len(texts), len(statements))


t0 = time.time()
scores = {"val_q1_long": nli_scores(q1_val["text"].tolist(), long_trained),
          "val_q1_short": nli_scores(q1_val["text"].tolist(), short_trained),
          "val_q2_short": nli_scores(q2_val["text"].tolist(), SHORT_Q2),
          "test_q1_short": nli_scores(test["text"].tolist(), short_all),
          "test_q2_short": nli_scores(test["text"].tolist(), SHORT_Q2)}
print(f"scored in {(time.time() - t0) / 60:.1f} min", flush=True)

np.savez_compressed(OUT / "nli_alt_scores.npz", **scores)
q1_val[["row_id"]].to_csv(OUT / "val_q1_rows.csv", index=False)
(OUT / "nli_alt_wording.json").write_text(json.dumps({"q1_template": SHORT_TEMPLATE, "q2": SHORT_Q2,
                                                      "q1_ids": cards_all}, indent=2))
print("saved:", ", ".join(f"{k} {v.shape}" for k, v in scores.items()))