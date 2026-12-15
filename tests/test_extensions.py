"""Synthetic-only checks for numeric exports, summaries, and chunk fine-tuning."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from nlp_benchmark.__main__ import main
from nlp_benchmark.data import generate, load, TRAITS
from nlp_benchmark.evaluation import Settings
from nlp_benchmark.extensions import (EXTENSION_FILE, extractive_summary, load_companions, make_companions)
from nlp_benchmark.feature_schema import LIWC_COLUMNS
from nlp_benchmark.roberta import (Training, TinyTokenizer, build_chunks, chunk_indices, evaluate_roberta,
                                   pool_predictions, split_training_cases, training_labels, validate_training)


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        generate(self.root / "input", n=20, seed=42, extended=True)
        self.frame, self.manifest = load(self.root / "input")

    def test_exact_numeric_schema_and_no_target_columns(self):
        self.assertEqual(len(LIWC_COLUMNS), 117)
        self.assertEqual(len(set(LIWC_COLUMNS)), 117)
        other = load_companions(self.root / "input", self.frame, self.manifest)
        self.assertFalse(set(TRAITS) & set(other.columns))
        self.assertEqual(other["ID"].tolist(), self.frame["ID"].tolist())
        np.testing.assert_array_equal(other["WC"], self.frame["Transcript"].str.split().str.len())

    def test_companions_do_not_use_targets_or_row_order(self):
        original = make_companions(self.frame, 42).set_index("ID").sort_index()
        changed = self.frame.copy()
        changed[list(TRAITS)] = 99
        changed = changed.sample(frac=1, random_state=3)
        actual = make_companions(changed, 42).set_index("ID").sort_index()
        pd.testing.assert_frame_equal(original, actual)

    def test_companion_hash_and_cohort_mismatches_stop(self):
        path = self.root / "input" / EXTENSION_FILE
        other = pd.read_csv(path)
        other.loc[0, "ID"] = "DEMO_9999"
        other.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "hash"):
            load_companions(self.root / "input", self.frame, self.manifest)
        self.manifest["companions"]["sha256"] = sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "cohort"):
            load_companions(self.root / "input", self.frame, self.manifest)

    def test_legacy_dataset_is_still_accepted_for_raw_minilm(self):
        folder = generate(self.root / "legacy", n=20)
        frame, manifest = load(folder)
        self.assertEqual(len(frame), 20)
        with self.assertRaisesRegex(ValueError, "extended"):
            load_companions(folder, frame, manifest)

    def test_summary_is_a_local_extract_not_inferred_scores(self):
        text = " ".join(f"Invented sentence {i}." for i in range(10))
        summary = extractive_summary(text)
        self.assertEqual(summary, " ".join(f"Invented sentence {i}." for i in range(6)))
        self.assertTrue(text.startswith(summary))
        with self.assertRaises(ValueError):
            extractive_summary(" ")

    def test_numeric_cli_runs_without_network_and_saves_aggregates(self):
        out = self.root / "numeric-output"
        with patch("socket.socket.connect", side_effect=AssertionError("No network in synthetic test")), redirect_stdout(io.StringIO()):
            main(["run", "--method", "liwc", "--data-dir", str(self.root / "input"), "--out", str(out)])
        summary = pd.read_csv(out / "liwc_schema_ridge_summary_SYNTHETIC.csv")
        folds = pd.read_csv(out / "liwc_schema_ridge_fold_metrics_SYNTHETIC.csv")
        self.assertEqual(len(summary), 5)
        self.assertEqual(len(folds), 25)
        self.assertNotIn("ID", folds.columns)
        config = json.loads((out / "run_config_SYNTHETIC.json").read_text())
        self.assertIn("NOT_REAL_LIWC", config["validation_scope"])

    def test_chunks_preserve_tokens_and_case_groups(self):
        tokenizer = TinyTokenizer()
        texts = [" ".join(["imagined"] * 40), "Invented short account.", "Another fictional account."]
        chunks, owners = build_chunks(texts, tokenizer, 16)
        reconstructed = [token for chunk, owner in zip(chunks, owners) if owner == 0 for token in chunk[1:-1]]
        self.assertEqual(reconstructed, tokenizer.encode(texts[0]))
        self.assertTrue(all(len(chunk) <= 16 for chunk in chunks))
        fit, val = split_training_cases(np.arange(10), 0.2, 42)
        self.assertFalse(set(fit) & set(val))
        self.assertEqual(set(fit) | set(val), set(range(10)))
        self.assertFalse(set(chunk_indices(owners, [0])) & set(chunk_indices(owners, [1, 2])))

    def test_chunk_pooling_returns_case_order_and_rejects_missing_cases(self):
        actual = pool_predictions([1, 3, 20, 90], [0, 0, 1, 2], [2, 0])
        np.testing.assert_equal(actual, [90, 2])
        with self.assertRaisesRegex(ValueError, "Missing chunks"):
            pool_predictions([1], [0], [1])

    def test_label_scaling_ignores_validation_and_test_targets(self):
        owners = np.array([0, 0, 1, 2, 3])
        target = np.array([10., 20., 900., -900.])
        original = training_labels(target, owners, np.array([0, 1, 2]), np.array([0, 1]))
        target[2:] = [123456, -98765]
        changed = training_labels(target, owners, np.array([0, 1, 2]), np.array([0, 1]))
        np.testing.assert_array_equal(original[0], changed[0])
        self.assertEqual(original[1:], (15, 5))
        with self.assertRaisesRegex(ValueError, "held-out"):
            training_labels(target, owners, np.array([0, 3]), np.array([0, 1]))

    def test_invalid_training_options_stop(self):
        for training in (Training(epochs=0), Training(max_length=1024), Training(learning_rate=np.nan)):
            with self.subTest(training=training), self.assertRaises(ValueError):
                validate_training(training)

    def test_real_tiny_roberta_training_updates_fresh_heads_without_network(self):
        from nlp_benchmark import roberta
        original_factory = roberta._new_model
        initialized = []

        def factory(training, seed):
            initialized.append(seed)
            return original_factory(training, seed)

        texts = ["Wholly fictional short activity account " + str(i) for i in range(20)]
        y = np.random.default_rng(42).uniform(0, 100, size=(20, 5))
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}), \
             patch("socket.socket.connect", side_effect=AssertionError("No network")), \
             patch.object(roberta, "_new_model", side_effect=factory), redirect_stdout(io.StringIO()):
            summary, folds, config, diagnostics = evaluate_roberta(
                texts, y, Settings(outer_folds=2),
                Training(backend="tiny-random", max_length=32, learning_rate=1e-3), traits=TRAITS[:2])
        self.assertEqual(len(initialized), 4)  # Fresh model for every trait/fold.
        self.assertEqual(len(folds), 4)
        self.assertTrue(folds["regression_head_updated"].all())
        self.assertTrue((folds["optimizer_steps"] > 0).all())
        self.assertTrue((folds["n_optimizer_cases"] + folds["n_validation_cases"] == folds["n_fit"]).all())
        self.assertFalse(config["pretrained"])
        self.assertEqual(len(summary), 2)
        self.assertEqual(diagnostics.loc[0, "n_cases"], 20)


if __name__ == "__main__":
    unittest.main()
