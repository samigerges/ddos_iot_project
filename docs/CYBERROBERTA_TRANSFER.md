# CyberRoBERTa CSV transfer-learning pilot

This experiment adapts the external CyberRoBERTa masked-language-model encoder
to this project's original 46-feature CICIoT2023 CSV data. It is a new
experiment, not a reproduction of the paper's 57-feature NFStream pipeline.
The dashboard and existing model bundles do not use this experimental model.
The [completed pilot results](CYBERROBERTA_TRANSFER_RESULTS.md) show the observed
transfer gain and the stronger tabular reference on the same small sample.

Sources:

- [CyberRoBERTa paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667479/)
- [Public checkpoint repository](https://huggingface.co/dhai1999/small-model-roberta-models)
- Pinned revision: `9b42afeeaa316bc2137e6c1a54b5a0fc51531243`
- Weight SHA-256: `041fcc00b090917bcd8c86af310b44aef036c2ede5a03390d8ffbbc55624c3b6`

## Input adaptation

Each row becomes a sequence of `csv_feature_00 = value` entries in saved CSV
column order. These 46 new tokenizer tokens do not imply equivalence to the
original NFStream features. Their embeddings and the classification head have
identical random initial values across all three neural arms.

The scaler fits only pilot training rows; float64 numbers use 17 significant digits.
Scientific notation omits the optional positive exponent sign because the
source tokenizer lacks a `+` piece and has no unknown-token fallback. Preparation
rejects unknown tokens and overlong sequences rather than truncating features.
It also rejects any identical tokenized input appearing in different partitions.

The source config has inconsistent BOS/EOS IDs. The adapter uses the actual
tokenizer IDs (BOS 2, EOS 3, PAD 0). The pretrained encoder weights are loaded
strictly, after removing the masked-language-model head. Classification uses
the first token's final hidden state and a new linear head.

## Pilot protocol

The default task is eight families. `--task binary` instead retains only
Benign and DDoS; it does not merge every attack into DDoS.

Preparation scans **only `data/raw/train/train.csv`** using a per-class random
priority reservoir over the complete file. It removes non-finite rows,
duplicate sampled feature vectors, and sampled vectors with conflicting labels
before partitioning. It saves source row indices and the source file's SHA-256.
The small pilot partitions are class-balanced, unlike the natural distribution.
No device/session/capture-disjoint claim is made.

All neural arms use the same data, head initialization, batch ordering, epoch
budget and optimizer settings. Each arm selects an epoch using validation
macro-F1, then evaluates its selected checkpoint on the pilot holdout:

1. `scratch`: the same transformer architecture with random encoder weights.
2. `frozen`: the pretrained encoder is frozen; only the classification head learns.
3. `finetune`: pretrained encoder and new head both learn.

A histogram gradient boosting baseline trains on the same numeric training rows.
Reports include macro-F1, weighted-F1, accuracy, balanced accuracy, per-class
precision/recall/F1, confusion matrices and Benign false-positive rate.

The official test CSV is never opened. This pilot's holdout is development
evidence, not an official final test or a directly comparable paper result.
External source-pretraining overlap remains unknown: the paper used benign
CICIoT2023 PCAPs, and no source-row manifest establishes that our target rows
were excluded. Even unlabeled exposure matters for that interpretation.

## Run

Install the optional libraries in the existing project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-transfer.txt
.\.venv\Scripts\python.exe src/transfer_cyberroberta.py download
.\.venv\Scripts\python.exe src/transfer_cyberroberta.py prepare --task 8class --output outputs/transfer/cyberroberta_8class_pilot_v2 --train-per-class 64 --validation-per-class 32 --holdout-per-class 64
.\.venv\Scripts\python.exe src/transfer_cyberroberta.py run --run-dir outputs/transfer/cyberroberta_8class_pilot_v2 --epochs 3 --batch-size 8 --threads 4
```

The base project and optional PyTorch runtime in `requirements-rnn.txt` are also
required. CUDA requires a CUDA-enabled PyTorch installation and `--device cuda`.
The current project PyTorch installation is CPU-only.

Choose a new output directory for another experiment. A run's training settings
are frozen on first execution. Completed arms may be reused only with exactly
the same settings; an interrupted incomplete arm is not silently overwritten.

Outputs include `protocol.json`, `split_manifest.csv`, fitted scaler and tokenizer,
prepared arrays, per-arm model weights/training histories/metrics,
`comparison.csv`, and `report.json`. Downloads remain in the ignored local cache.
The `seconds` field is elapsed wall time, which includes pauses or host suspension;
it is not a controlled CPU-cost measurement. The initial run crossed a host
connection interruption, so its elapsed times should not be used for speed comparisons.
The source model repository has no model card or declared license in its metadata;
this project does not redistribute the downloaded weights.

## Interpretation

Use macro-F1 and per-class recall to judge this balanced multiclass pilot.
Report the transfer-minus-scratch difference and compare both with the tabular
baseline. A single small, one-seed pilot establishes feasibility only; broader
claims require independent splits/seeds, more data and explicit source overlap
accounting. The paper's Edge-IIoTset scores are not expected CICIoT2023 scores.
