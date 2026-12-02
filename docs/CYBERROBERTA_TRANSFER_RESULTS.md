# CyberRoBERTa CSV transfer pilot results

Completed 29 November 2026. The CSV adaptation runs successfully, but it is not
competitive with a tabular classifier under this pilot's fixed training budget.
Keep the established project models in use. This result does not establish that
CyberRoBERTa is generally inferior, or that a larger/differently configured
adaptation could not improve.

## Comparison

Run: `outputs/transfer/cyberroberta_8class_pilot_v2`.

| Model | Validation macro-F1 | Pilot holdout accuracy | Pilot holdout macro-F1 | Benign false-positive rate |
|---|---:|---:|---:|---:|
| Random transformer | 10.00% | 20.70% | 9.93% | 100.00% |
| Frozen pretrained encoder | 13.77% | 24.80% | 14.93% | 100.00% |
| Fine-tuned pretrained encoder | 28.10% | 36.33% | 28.89% | 100.00% |
| Histogram gradient boosting | **84.33%** | **80.66%** | **80.75%** | **20.31%** |

Fine-tuning gains 18.96 percentage points of holdout macro-F1 over random
initialization at the same neural training budget. It remains 51.87 points below
the tabular reference. The tabular reference also wins on validation, so that
selection does not depend on the holdout. All neural arms misclassify every one
of the 64 Benign holdout rows. Even the tabular reference misclassifies 13 of
those rows; it is a small-data reference, not a deployment recommendation.

## Protocol and limitations

- Eight standard CICIoT2023 families; 46 original numeric features.
- Scanned all 5,491,971 rows of the existing training CSV; no official test read.
- Class-balanced partitions: 64 training, 32 validation, and 64 holdout rows per
  class, totaling 512/256/512 rows.
- One seed (42), three epochs per neural arm, batch size 8; AdamW with encoder
  learning rate 0.00005 and head learning rate 0.001. Each arm selects its epoch
  by validation macro-F1. The frozen arm trains only its head.
- Training-only StandardScaler; 46 new CSV feature tokens and float64 numeric
  serialization with 17 significant digits; no feature truncation.
- Zero full raw-feature-vector or tokenized-input overlaps across pilot splits.
  Float32 numeric inputs to the tabular baseline also have zero cross-split overlaps.
- This is a new representation, not the paper's NFStream pipeline. External
  source-pretraining overlap with target rows remains unknown; no clean
  out-of-pretraining-data claim is made.
- No independent seeds, capture/device-disjoint evaluation, or full-data
  hyperparameter study. Scores are not directly comparable with official tests
  or the paper's Edge-IIoTset scores.
- A host interruption/suspension inflated scratch elapsed wall time. Do not use
  these elapsed times as model speed benchmarks.

The initial `v1` attempt was rejected before accepting results because rounded
numeric serialization produced identical tokenized inputs across partitions.
The corrected `v2` uses full float64 precision and rejects such overlap during
preparation. The rejected attempt is marked locally with `REJECTED.json`.

## Verification and artifacts

Three focused tests pass: duplicate/conflicting-label isolation, numeric
serialization precision, and strict encoder loading with matching initialization
and freezing controls. Runtime verification confirms all 101 original encoder
tensors remain unchanged in the frozen trained checkpoint. The fine-tuned
checkpoint is also reloaded strictly and checked for finite classification outputs.

The [experiment guide](CYBERROBERTA_TRANSFER.md) contains installation and repeat
commands. The local run directory holds `report.json`, `comparison.csv`,
`artifact_verification.json`, `protocol.json`, `split_manifest.csv`, the scaler
and tokenizer, prepared arrays, and the three trained neural checkpoints with
per-class metrics and training histories. The tabular checkpoint is saved too.

Checkpoint revision: `9b42afeeaa316bc2137e6c1a54b5a0fc51531243`.
Original weight SHA-256:
`041fcc00b090917bcd8c86af310b44aef036c2ede5a03390d8ffbbc55624c3b6`.
Training source SHA-256:
`ede08dc57e57369fcf35a2b1ea81b81bad0a9a2ad91bc08eceb646bd89117b04`.
