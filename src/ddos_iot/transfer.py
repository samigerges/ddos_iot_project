"""CICIoT CSV adaptation of CyberRoBERTa, separate from published benchmarks.

New CSV feature tokens deliberately do not impersonate NFStream features.
Source pretraining overlap with CICIoT2023 cannot be excluded without manifests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.preprocessing import StandardScaler

from .attack_families import FAMILY_NAMES, map_family_labels
from .paths import PROJECT_ROOT, RAW_TRAIN_FILE

REPO = "dhai1999/small-model-roberta-models"
REVISION = "9b42afeeaa316bc2137e6c1a54b5a0fc51531243"
WEIGHT_SHA256 = "041fcc00b090917bcd8c86af310b44aef036c2ede5a03390d8ffbbc55624c3b6"
DEFAULT_CHECKPOINT = PROJECT_ROOT / ".cache" / "cyberroberta" / REVISION
MODES = ("scratch", "frozen", "finetune")


def download(args):
    import urllib.request
    args.checkpoint.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        path = args.checkpoint / name
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/final_network_roberta20/{name}"
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            temporary.replace(path)
        files[name] = {"url": url, "sha256": sha256(path), "bytes": path.stat().st_size}
    if files["model.safetensors"]["sha256"] != WEIGHT_SHA256:
        raise ValueError("Downloaded weights failed the pinned checksum check.")
    write_json(args.checkpoint / "download_manifest.json", {"revision": REVISION, "files": files})
    print(f"Verified checkpoint: {args.checkpoint}", flush=True)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sample_source(path, task, per_class, seed, chunk_size=100000):
    """Uniform priority reservoir per class across the entire source file."""
    features = list(pd.read_csv(path, nrows=0).columns)
    features.remove("label")
    if len(features) != 46:
        raise ValueError("Use the original 46-feature CSV with a label column.")
    names = ["Benign", "DDoS"] if task == "binary" else list(FAMILY_NAMES)
    rng = np.random.default_rng(seed)
    pools = {name: pd.DataFrame() for name in names}
    counts = dict.fromkeys(names, 0)
    offset = 0
    for chunk in pd.read_csv(path, chunksize=chunk_size):
        raw_labels = chunk["label"].astype("string").str.strip()
        labels = map_family_labels(raw_labels)
        values = chunk[features].apply(pd.to_numeric, errors="coerce")
        valid = np.isfinite(values.to_numpy()).all(axis=1) & labels.isin(names).to_numpy()
        rows = values.loc[valid].copy()
        rows["label"] = labels.loc[valid].to_numpy()
        rows["source_row"] = np.arange(offset, offset + len(chunk))[valid]
        rows["priority"] = rng.random(len(rows))
        offset += len(chunk)
        for name in names:
            group = rows.loc[rows.label == name]
            counts[name] += len(group)
            pools[name] = pd.concat([pools[name], group], ignore_index=True).nsmallest(per_class * 4, "priority")
    sample = pd.concat(list(pools.values()), ignore_index=True)
    hashes = pd.util.hash_pandas_object(sample[features], index=False)
    conflicts = sample.groupby(hashes)["label"].nunique()
    sample = sample.loc[~hashes.isin(conflicts.index[conflicts > 1])]
    sample = sample.drop_duplicates(subset=features)
    parts = []
    for name in names:
        group = sample.loc[sample.label == name].nsmallest(per_class, "priority")
        if len(group) < per_class:
            raise ValueError(f"Only {len(group)} unique, unambiguous {name} rows; need {per_class}.")
        parts.append(group)
    return pd.concat(parts, ignore_index=True).drop(columns="priority"), features, names, {
        "source_rows_scanned": offset, "eligible_source_counts": counts,
        "sampling": "uniform per-class priority reservoir, 4x oversampling then sampled-feature deduplication",
        "conflicting_feature_hashes_removed": int((conflicts > 1).sum()),
    }


def split_sample(sample, names, train_count, valid_count, holdout_count):
    """Balanced pilot partitions, already deduplicated by full raw feature vector."""
    blocks = {name: [] for name in ("train", "validation", "holdout")}
    for label in names:
        rows = sample.loc[sample.label == label]
        for name, start, size in (("train", 0, train_count),
                                  ("validation", train_count, valid_count),
                                  ("holdout", train_count + valid_count, holdout_count)):
            blocks[name].append(rows.iloc[start:start + size])
    return {name: pd.concat(parts, ignore_index=True) for name, parts in blocks.items()}


def serialize(values, feature_count):
    # The source tokenizer has no '+' vocabulary piece and no unknown fallback.
    # Positive exponent signs are optional; omit them without changing the value.
    return [" ".join(f"csv_feature_{i:02d} = {float(row[i]):.17g}".replace("e+", "e") for i in range(feature_count))
            for row in values]


def prepare(args):
    from tokenizers import Tokenizer
    checkpoint = args.checkpoint.resolve()
    if sha256(checkpoint / "model.safetensors") != WEIGHT_SHA256:
        raise ValueError("Checkpoint checksum does not match pinned public weights.")
    source = args.source.resolve()
    if source != RAW_TRAIN_FILE.resolve():
        raise ValueError("This pilot accepts only data/raw/train/train.csv; official tests are excluded.")
    if args.output.exists():
        raise ValueError("Choose a new output directory; experiments are never overwritten.")
    sample, features, names, audit = sample_source(
        source, args.task, args.train_per_class + args.validation_per_class + args.holdout_per_class, args.seed)
    splits = split_sample(sample, names, args.train_per_class, args.validation_per_class, args.holdout_per_class)
    scaler = StandardScaler().fit(splits["train"][features])
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    original_vocab = tokenizer.get_vocab_size()
    tokenizer.add_tokens([f"csv_feature_{i:02d}" for i in range(len(features))])
    arrays = {}
    lengths = {}
    for name, frame in splits.items():
        text = serialize(scaler.transform(frame[features]), len(features))
        encodings = tokenizer.encode_batch(text)
        if any(tokenizer.token_to_id("<unk>") in item.ids for item in encodings):
            raise ValueError("Unknown tokens in serialized features; inspect the adapter.")
        lengths[name] = max(len(item.ids) for item in encodings)
        if lengths[name] > args.max_length:
            raise ValueError(f"{name} needs {lengths[name]} tokens; increase --max-length. No silent truncation.")
        ids = np.full((len(frame), args.max_length), tokenizer.token_to_id("<pad>"), dtype=np.int64)
        mask = np.zeros_like(ids)
        for index, encoding in enumerate(encodings):
            ids[index, :len(encoding.ids)] = encoding.ids
            mask[index, :len(encoding.ids)] = 1
        arrays[f"{name}_ids"], arrays[f"{name}_mask"] = ids, mask
        arrays[f"{name}_y"] = np.array([names.index(label) for label in frame.label], dtype=np.int64)
        arrays[f"{name}_values"] = scaler.transform(frame[features]).astype(np.float32)
    split_hashes = {name: set(pd.util.hash_pandas_object(frame[features], index=False))
                    for name, frame in splits.items()}
    if any(split_hashes[a] & split_hashes[b] for a, b in
           (("train", "validation"), ("train", "holdout"), ("validation", "holdout"))):
        raise ValueError("Duplicate feature vectors crossed pilot partitions.")
    encoded_sets = {name: {row.tobytes() for row in arrays[f"{name}_ids"]} for name in splits}
    encoded_overlap = {f"{a}_{b}": len(encoded_sets[a] & encoded_sets[b]) for a, b in
                       (("train", "validation"), ("train", "holdout"), ("validation", "holdout"))}
    if any(encoded_overlap.values()):
        raise ValueError(f"Tokenized feature vectors crossed pilot partitions: {encoded_overlap}")
    args.output.mkdir(parents=True)
    tokenizer.save(str(args.output / "tokenizer.json"))
    joblib.dump(scaler, args.output / "scaler.joblib")
    np.savez_compressed(args.output / "data.npz", **arrays)
    manifest = pd.concat([frame.assign(split=name) for name, frame in splits.items()])
    manifest[["source_row", "label", "split"]].to_csv(args.output / "split_manifest.csv", index=False)
    write_json(args.output / "protocol.json", {
        "task": args.task, "seed": args.seed, "checkpoint": str(checkpoint),
        "source_model": REPO, "revision": REVISION, "weight_sha256": WEIGHT_SHA256,
        "source": str(source), "source_sha256": sha256(source), "features": features, "classes": names,
        "original_vocab_size": original_vocab, "vocab_size": tokenizer.get_vocab_size(),
        "max_length": args.max_length, "observed_max_lengths": lengths,
        "special_ids": {key: tokenizer.token_to_id(token) for key, token in
                        (("bos_token_id", "<s>"), ("eos_token_id", "</s>"), ("pad_token_id", "<pad>"))},
        "rows": {name: len(frame) for name, frame in splits.items()}, "data_audit": audit,
        "evaluation_scope": "Balanced pilot holdout drawn solely from the existing training CSV; not official test performance.",
        "pretraining_overlap": "Unknown: external pretraining includes CICIoT2023 benign PCAPs; source manifests unavailable.",
        "encoded_overlap_counts": encoded_overlap,
        "adaptation": "46 new CSV feature tokens; training-only StandardScaler; float64 values formatted to 17 significant digits; CLS readout.",
        "paper_reproduction": False,
        "source_config_note": "Use tokenizer BOS=2/EOS=3 rather than inconsistent source config BOS=0/EOS=2.",
    })
    print(json.dumps({"prepared": str(args.output), "max_lengths": lengths}), flush=True)


def metrics(y, pred, names):
    report = classification_report(y, pred, labels=np.arange(len(names)), target_names=names,
                                   zero_division=0, output_dict=True)
    benign = names.index("Benign")
    normal = y == benign
    return {"accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
            "benign_false_positive_rate": float(np.mean(pred[normal] != benign)),
            "classification_report": report,
            "confusion_matrix": confusion_matrix(y, pred, labels=np.arange(len(names))).tolist()}


def make_network(protocol, mode):
    import torch
    from safetensors.torch import load_file
    from transformers import RobertaConfig, RobertaModel
    torch.manual_seed(protocol["seed"])
    config = RobertaConfig.from_json_file(str(Path(protocol["checkpoint"]) / "config.json"))
    for key, value in protocol["special_ids"].items():
        setattr(config, key, value)
    encoder = RobertaModel(config, add_pooling_layer=False)
    if mode != "scratch":
        state = load_file(str(Path(protocol["checkpoint"]) / "model.safetensors"))
        state = {key.removeprefix("roberta."): value for key, value in state.items() if key.startswith("roberta.")}
        encoder.load_state_dict(state, strict=True)
    # Identical random initial embeddings for the new schema in every arm.
    torch.manual_seed(protocol["seed"] + 1)
    encoder.resize_token_embeddings(protocol["vocab_size"], mean_resizing=False)
    if mode == "frozen":
        encoder.requires_grad_(False)
    torch.manual_seed(protocol["seed"] + 2)
    head = torch.nn.Linear(config.hidden_size, len(protocol["classes"]))
    return torch.nn.ModuleDict({"encoder": encoder, "head": head})


def logits(network, ids, mask):
    length = int(mask.sum(dim=1).max().item())
    ids, mask = ids[:, :length], mask[:, :length]
    hidden = network["encoder"](input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
    return network["head"](hidden)


def train_arm(args, protocol, data, mode):
    import torch
    from safetensors.torch import save_file
    out = args.run_dir / mode
    if out.exists():
        raise ValueError(f"Arm already exists: {out}. Use a fresh experiment.")
    out.mkdir()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; use --device cpu or install CUDA PyTorch.")
    network = make_network(protocol, mode).to(device)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in network["encoder"].parameters() if p.requires_grad], "lr": args.learning_rate},
        {"params": network["head"].parameters(), "lr": args.head_learning_rate}], weight_decay=.01)
    tensors = {key: torch.tensor(data[key], device=device) for key in data.files if not key.endswith("values")}
    generator = torch.Generator().manual_seed(protocol["seed"])
    history, best_f1, best_state = [], -1., None
    start = time.perf_counter()
    def predict(split):
        network.eval()
        with torch.no_grad():
            return np.concatenate([logits(network, tensors[f"{split}_ids"][begin:begin + args.batch_size],
                                          tensors[f"{split}_mask"][begin:begin + args.batch_size]).argmax(1).cpu().numpy()
                                   for begin in range(0, len(data[f"{split}_y"]), args.batch_size)])
    for epoch in range(1, args.epochs + 1):
        network.train()
        if mode == "frozen":
            network["encoder"].eval()
        order = torch.randperm(len(data["train_y"]), generator=generator)
        total = 0.
        for begin in range(0, len(order), args.batch_size):
            idx = order[begin:begin + args.batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            scores = logits(network, tensors["train_ids"][idx], tensors["train_mask"][idx])
            loss = torch.nn.functional.cross_entropy(scores, tensors["train_y"][idx])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(idx)
        val = metrics(data["validation_y"], predict("validation"), protocol["classes"])
        history.append({"epoch": epoch, "loss": total / len(order), "validation_macro_f1": val["macro_f1"]})
        print(json.dumps({"mode": mode, **history[-1]}), flush=True)
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
    network.load_state_dict(best_state)
    save_file(best_state, str(out / "model.safetensors"))
    result = {"mode": mode, "selected_validation_macro_f1": best_f1,
              "seconds": time.perf_counter() - start,
              "validation": metrics(data["validation_y"], predict("validation"), protocol["classes"]),
              "holdout": metrics(data["holdout_y"], predict("holdout"), protocol["classes"])}
    write_json(out / "metrics.json", result)
    write_json(out / "training.json", {"history": history, "epochs": args.epochs, "batch_size": args.batch_size,
                                     "learning_rate": args.learning_rate, "head_learning_rate": args.head_learning_rate,
                                     "device": device, "threads": args.threads, "torch_version": torch.__version__})
    return result


def run(args):
    from importlib.metadata import version
    import torch
    torch.set_num_threads(args.threads)
    protocol = json.loads((args.run_dir / "protocol.json").read_text())
    settings = {key: value for key, value in vars(args).items() if key not in ("run_dir", "command")}
    settings_path = args.run_dir / "run_settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Training settings differ from this run's frozen settings. Use a fresh run.")
    write_json(settings_path, settings)
    if sha256(Path(protocol["checkpoint"]) / "model.safetensors") != WEIGHT_SHA256:
        raise ValueError("Checkpoint checksum mismatch.")
    data = np.load(args.run_dir / "data.npz", allow_pickle=False)
    results = []
    for mode in MODES:
        path = args.run_dir / mode / "metrics.json"
        results.append(json.loads(path.read_text()) if path.exists() else train_arm(args, protocol, data, mode))
    baseline_path = args.run_dir / "tabular_baseline.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                               early_stopping=False, random_state=protocol["seed"])
        model.fit(data["train_values"], data["train_y"])
        baseline = {"mode": "tabular_baseline",
                    "validation": metrics(data["validation_y"], model.predict(data["validation_values"]), protocol["classes"]),
                    "holdout": metrics(data["holdout_y"], model.predict(data["holdout_values"]), protocol["classes"])}
        joblib.dump(model, args.run_dir / "tabular_baseline.joblib")
        write_json(baseline_path, baseline)
    summary = [{"mode": item["mode"], "validation_macro_f1": item["validation"]["macro_f1"],
                **{key: item["holdout"][key] for key in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "benign_false_positive_rate")}}
               for item in [*results, baseline]]
    pd.DataFrame(summary).to_csv(args.run_dir / "comparison.csv", index=False)
    write_json(args.run_dir / "report.json", {"protocol": protocol, "comparison": summary,
        "development_winner": max(summary, key=lambda item: item["validation_macro_f1"])["mode"],
        "timing_note": "Elapsed wall times include any host pauses and are not controlled CPU speed benchmarks.",
        "runtime_versions": {name: version(name) for name in
                             ("torch", "transformers", "tokenizers", "safetensors", "numpy", "pandas", "scikit-learn")},
        "limitation": "Single-seed, small balanced CSV adaptation pilot. External pretraining overlap unknown. No official test evaluation."})
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("download")
    fetch.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, default=RAW_TRAIN_FILE)
    prep.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--task", choices=("binary", "8class"), default="8class")
    prep.add_argument("--train-per-class", type=int, default=64)
    prep.add_argument("--validation-per-class", type=int, default=16)
    prep.add_argument("--holdout-per-class", type=int, default=16)
    prep.add_argument("--max-length", type=int, default=512)
    prep.add_argument("--seed", type=int, default=42)
    fit = sub.add_parser("run")
    fit.add_argument("--run-dir", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--batch-size", type=int, default=8)
    fit.add_argument("--learning-rate", type=float, default=5e-5)
    fit.add_argument("--head-learning-rate", type=float, default=1e-3)
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    fit.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if key in {"epochs", "batch_size", "threads", "train_per_class", "validation_per_class", "holdout_per_class"} and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.command == "prepare" and not 2 <= args.max_length <= 512:
        parser.error("--max-length must be between 2 and 512")
    {"download": download, "prepare": prepare, "run": run}[args.command](args)
