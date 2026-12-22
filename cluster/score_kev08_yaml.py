import json
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "results" / "baselines" / "kev-0.8b"
SERVER = "http://127.0.0.1:8009"

opt = json.loads((BASE / "choices" / "options.json").read_text(encoding="utf-8"))
test = pd.read_parquet(BASE / "sets" / "test.parquet").reset_index(drop=True)
ids46 = opt["trained"] + ["none"]
ids66 = opt["trained"] + opt["untrained"] + ["none"]

FALLACY = {"type": "noul", "instructions": "Does the text contain a fallacy?",
           "criteria": {"true": opt["q2"][0], "false": opt["q2"][1]}}
INSTRUCTIONS = "Which fallacy does the text contain?"
TYPE46 = {"type": "choice", "instructions": INSTRUCTIONS,
          "criteria": {**{t: opt["cards"][t] for t in opt["trained"]}, "none": opt["none"]}}
TYPE66 = {"type": "choice", "instructions": INSTRUCTIONS,
          "criteria": {**{t: opt["cards"][t] for t in opt["trained"] + opt["untrained"]}, "none": opt["none"]}}

client = httpx.Client(timeout=600, trust_env=False)
model_info = client.get(f"{SERVER}/v1/models").json()
print("serving:", {k: model_info["models"][0].get(k) for k in ["run", "device", "dtype", "temperature"]}, flush=True)


def ask(text, questions):
    r = client.post(f"{SERVER}/v1/systemone", json={"state": text, "model": "kev-latest", "questions": questions})
    r.raise_for_status()
    return r.json()


rows = np.flatnonzero(test["source"].isin(["yaml_example", "yaml_counterexample"]).to_numpy())
p_fallacy = np.full(len(test), np.nan)
probs46 = np.full((len(test), len(ids46)), np.nan)
probs66 = np.full((len(test), len(ids66)), np.nan)
t0 = time.time()
for n, i in enumerate(rows, 1):
    answer = ask(test["text"][i], {"fallacy": FALLACY, "type46": TYPE46, "type66": TYPE66})["answers"]
    p_fallacy[i] = answer["fallacy"]["noul"]
    probs46[i] = [answer["type46"]["probabilities"][t] for t in ids46]
    probs66[i] = [answer["type66"]["probabilities"][t] for t in ids66]
    if n % 50 == 0:
        print(f"YAML: {n}/{len(rows)} texts, {(time.time() - t0) / 60:.1f} min", flush=True)

np.savez_compressed(OUT / "kev_yaml_scores.npz", p_fallacy=p_fallacy, probs46=probs46, probs66=probs66)
(OUT / "kev_yaml_option_ids.json").write_text(json.dumps({"ids46": ids46, "ids66": ids66}, indent=2))
print(f"saved to {OUT}: {len(rows)} YAML texts ({test['source'][rows].value_counts().to_dict()})")