import json
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "results" / "baselines" / "kev-0.8b"
SERVER = "http://127.0.0.1:8009"
TIMED_TEXTS = 100
WARM_UP = 10

opt = json.loads((BASE / "choices" / "options.json").read_text(encoding="utf-8"))
test = pd.read_parquet(BASE / "sets" / "test.parquet").reset_index(drop=True)
q2_val = pd.read_parquet(BASE / "choices" / "q2_val.parquet").reset_index(drop=True)
trained = opt["trained"]
touche = test["source"].eq("touche_test") & test["has_fallacy"].astype(bool)
types8 = sorted({t for v in test.loc[touche, "yaml_ids"] for t in v})
assert len(types8) == 8

FALLACY = {"type": "noul", "instructions": "Does the text contain a fallacy?",
           "criteria": {"true": opt["q2"][0], "false": opt["q2"][1]}}
TYPE46 = {"type": "choice", "instructions": "Which fallacy does the text contain?",
          "criteria": {**{t: opt["cards"][t] for t in trained}, "none": opt["none"]}}
TYPE8 = {"type": "choice", "instructions": "Which fallacy does the text contain?",
         "criteria": {t: opt["cards"][t] for t in types8}}
ids46 = trained + ["none"]

client = httpx.Client(timeout=600, trust_env=False)
model_info = client.get(f"{SERVER}/v1/models").json()
print("serving:", {k: model_info["models"][0].get(k) for k in ["run", "device", "dtype", "temperature"]}, flush=True)


def ask(text, questions):
    r = client.post(f"{SERVER}/v1/systemone", json={"state": text, "model": "kev-latest", "questions": questions})
    r.raise_for_status()
    return r.json()


# warm-up on validation texts, then timing on test texts seen for the first time
for t in q2_val["text"].iloc[:WARM_UP]:
    ask(t, {"fallacy": FALLACY, "type": TYPE46})
sample = test.sample(TIMED_TEXTS, random_state=42)["text"].tolist()
wall_ms, model_ms = [], []
for t in sample:
    start = time.perf_counter()
    answer = ask(t, {"fallacy": FALLACY, "type": TYPE46})
    wall_ms.append((time.perf_counter() - start) * 1000)
    model_ms.append(answer["latency_ms"])
speed = {"texts": len(sample), "warm_up": WARM_UP, "server": model_info["models"][0],
         "model_median_ms": float(np.median(model_ms)), "model_p95_ms": float(np.percentile(model_ms, 95)),
         "wall_median_ms": float(np.median(wall_ms)), "wall_p95_ms": float(np.percentile(wall_ms, 95))}
print(f"Kev, both answers per text: model time median {speed['model_median_ms']:.0f} ms (95% under {speed['model_p95_ms']:.0f}), "
      f"with HTTP median {speed['wall_median_ms']:.0f} ms", flush=True)

# validation: fallacy or not only, for Kev's own threshold
val_p = np.array([ask(t, {"fallacy": FALLACY})["answers"]["fallacy"]["noul"] for t in q2_val["text"]])
print(f"validation scored: {len(val_p)} texts", flush=True)

# test: Touché and MAFALDA texts; Touché gets its 8 types, MAFALDA the 45 trained types + none
p_fallacy = np.full(len(test), np.nan)
probs46 = np.full((len(test), len(ids46)), np.nan)
probs8 = np.full((len(test), len(types8)), np.nan)
rows = np.flatnonzero(test["source"].isin(["touche_test", "mafalda"]).to_numpy())
t0 = time.time()
for n, i in enumerate(rows, 1):
    is_touche = test["source"][i] == "touche_test"
    answer = ask(test["text"][i], {"fallacy": FALLACY, "type": TYPE8 if is_touche else TYPE46})["answers"]
    p_fallacy[i] = answer["fallacy"]["noul"]
    probs = answer["type"]["probabilities"]
    if is_touche:
        probs8[i] = [probs[t] for t in types8]
    else:
        probs46[i] = [probs[t] for t in ids46]
    if n % 100 == 0:
        print(f"test: {n}/{len(rows)} texts, {(time.time() - t0) / 60:.1f} min", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / "kev_scores.npz", p_fallacy=p_fallacy, probs46=probs46, probs8=probs8, val_p_fallacy=val_p)
(OUT / "kev_option_ids.json").write_text(json.dumps({"ids46": ids46, "types8": types8, "fallacy": FALLACY,
                                                    "type_instructions": TYPE46["instructions"]}, indent=2))
(OUT / "speed_a100.json").write_text(json.dumps(speed, indent=2))
test[["row_id"]].to_csv(OUT / "test_rows.csv", index=False)
q2_val[["row_id"]].to_csv(OUT / "val_rows.csv", index=False)
print(f"saved to {OUT}: test {len(rows)} texts, validation {len(val_p)} texts")