"""Partition isolation and encoder transfer contracts for the optional pilot."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ddos_iot.transfer import make_network, sample_source, serialize, split_sample


class TransferDataTests(unittest.TestCase):
    def test_serialization_keeps_exponents_without_unsupported_plus(self):
        text = serialize(np.array([[1.23e10, -0.00123]]), 2)[0]
        self.assertNotIn("+", text)
        self.assertIn("csv_feature_00 = 12300000000", text)
        self.assertIn("csv_feature_01 = -0.00123", text)
        close_values = np.array([[1.0000000001], [1.0000000002]])
        self.assertNotEqual(*serialize(close_values, 1))

    def test_deduplicates_features_and_removes_conflicting_labels_before_split(self):
        rng = np.random.default_rng(7)
        features = [f"feature_{i}" for i in range(46)]
        frame = pd.DataFrame(rng.normal(size=(80, 46)), columns=features)
        frame["label"] = ["BenignTraffic"] * 40 + ["DDoS-SYN_Flood"] * 40
        duplicate = frame.iloc[[0]].copy()
        conflict = frame.iloc[[1]].copy()
        conflict["label"] = "DDoS-SYN_Flood"
        frame = pd.concat([frame, duplicate, conflict], ignore_index=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory:
            path = Path(directory) / "source.csv"
            frame.to_csv(path, index=False)
            sample, columns, names, audit = sample_source(path, "binary", 12, 42, chunk_size=17)
            repeat, _, _, _ = sample_source(path, "binary", 12, 42, chunk_size=17)
        pd.testing.assert_frame_equal(sample, repeat)
        self.assertEqual(audit["conflicting_feature_hashes_removed"], 1)
        self.assertEqual(sample.duplicated(subset=columns).sum(), 0)
        splits = split_sample(sample, names, 6, 3, 3)
        hashes = {name: set(pd.util.hash_pandas_object(rows[columns], index=False))
                  for name, rows in splits.items()}
        self.assertFalse(hashes["train"] & hashes["holdout"])
        self.assertFalse(hashes["validation"] & hashes["holdout"])
        self.assertEqual(splits["train"].label.value_counts().tolist(), [6, 6])


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                        ("torch", "transformers", "safetensors")), "optional transfer runtime")
class TransferWeightTests(unittest.TestCase):
    def test_pretrained_encoder_is_loaded_and_new_embeddings_match_control(self):
        import torch
        from transformers import RobertaConfig, RobertaModel
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory:
            root = Path(directory)
            config = RobertaConfig(vocab_size=20, hidden_size=8, num_hidden_layers=1,
                                   num_attention_heads=2, intermediate_size=16)
            config.to_json_file(root / "config.json")
            source = RobertaModel(config, add_pooling_layer=False)
            source_state = {"roberta." + key: value.detach().contiguous()
                            for key, value in source.state_dict().items()}
            save_file(source_state, str(root / "model.safetensors"))
            protocol = {"seed": 42, "checkpoint": str(root), "vocab_size": 23,
                        "special_ids": {"bos_token_id": 2, "eos_token_id": 3, "pad_token_id": 0},
                        "classes": ["Benign", "DDoS"]}
            frozen = make_network(protocol, "frozen")
            scratch = make_network(protocol, "scratch")
            tuned = make_network(protocol, "finetune")
            torch.testing.assert_close(frozen["encoder"].embeddings.word_embeddings.weight[:20],
                                       source.embeddings.word_embeddings.weight)
            torch.testing.assert_close(frozen["encoder"].embeddings.word_embeddings.weight[20:],
                                       scratch["encoder"].embeddings.word_embeddings.weight[20:])
            torch.testing.assert_close(frozen["head"].weight, scratch["head"].weight)
            self.assertTrue(all(not parameter.requires_grad for parameter in frozen["encoder"].parameters()))
            self.assertTrue(all(parameter.requires_grad for parameter in tuned["encoder"].parameters()))
            self.assertTrue(all(parameter.requires_grad for parameter in frozen["head"].parameters()))


if __name__ == "__main__":
    unittest.main()
