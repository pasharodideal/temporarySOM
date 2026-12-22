# SOM (Part of SOMLogic Project)

A fine-tuned DeBERTa-v3-base that detects fallacies in a text and names their type. Part of the SOMLogic Project.

## Specifications

- Base model: `microsoft/deberta-v3-base` (184M parameters), fine-tuned as a multiple-choice model
- Questions: fallacy detection (yes/no); fallacy classification (45 trained types + "no fallacy"); normative or epistemic argument
- Training data: 11,206 texts from CoCoLoFa, LOGIC, FLICC and Touché 2026 (validation: 1,860 texts)
- Training: 5 epochs, AdamW, learning rate 2e-5, 6% warm-up then linear decay, weight decay 0.01, batch 32, fp16, max length 512, seed 42; epoch 5 chosen on validation
- Calibration: temperature scaling fitted on validation; a text counts as a fallacy if its probability is at least 0.561, and every type with a probability of at least 0.18 is listed (both thresholds chosen on validation).
- Hardware: trained on one NVIDIA V100; 109 ms per text for both answers on one A100
- Test sets: Touché 2026 official test (233), MAFALDA (200), a newly-created set (by me, no LLM suffered during this process) (137 examples, 104 counterexamples), no-type fallacies (80)
- Comparisons: NLI DeBERTa-v3-base (zero-shot), Kev-0.8B and Kev-4B (zero-shot)

## Files

- `data/` – source datasets: CoCoLoFa, LOGIC, FLICC, Touché 2026, MAFALDA, and the fallacy type document `fallacies.yaml`
- `sets.ipynb` → `sets/` – training, validation and test sets
- `pairs.ipynb` → `choices/` – training tables for the final SOM (`pairs/`: tables of the earlier pairwise version)
- `train_som.py` – trains the SOM (job scripts for the GPU cluster in `cluster/`)
- `score_*.py` – score the SOM and the comparison models on the test sets
- `evaluate.ipynb` – evaluation, comparisons and error analysis
- `figures/`, `tables/` – results

## Order

`sets.ipynb` → `pairs.ipynb` → `train_som.py` → `score_*.py` → `evaluate.ipynb`
## Trained model

Download `som-model-v1.zip` from the [v1.0 release](https://github.com/pasharodideal/temporarySOM/releases/tag/v1.0) and unzip it into `results/som/epoch-5/`, so the folder reads `results/som/epoch-5/model/`. The answer options (cards) are in `choices/options.json`; the temperatures and thresholds are in `results_summary.json`.

## Third-party data

`data/fallacy-detection-master/`: Alhindi et al. (2022), from the authors' public GitHub repository, which has no licence file. Included only so `sets.ipynb` runs end to end; these texts were excluded from the SOM's training and test data. Please cite the original paper if you reuse it.