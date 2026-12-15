"""Behavioral checks using newly invented text, targets, and small toy matrices."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

from nlp_benchmark.__main__ import main
from nlp_benchmark.data import generate, load, validate_frame
from nlp_benchmark.evaluation import Settings, classification_scores, evaluate
from nlp_benchmark.text import chunk_text_for_encoder, encode_documents, pool_embeddings, token_count


class FakeTokenizer:
    def __init__(self):
        self.model_max_length = 12
        self.words = {}
        self.reverse = {}

    def encode(self, text, add_special_tokens=True):
        tokens = []
        for word in text.split():
            if word not in self.words:
                self.words[word] = len(self.words) + 10
                self.reverse[self.words[word]] = word
            tokens.append(self.words[word])
        return [1, *tokens, 2] if add_special_tokens else tokens

    def decode(self, tokens, **kwargs):
        return " ".join(self.reverse[i] for i in tokens)

    def num_special_tokens_to_add(self, pair=False):
        return 2


class FakeEncoder:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.max_seq_length = 12

    def encode(self, texts, **kwargs):
        return np.asarray([[len(text), len(text.split()), text.count(".")] for text in texts], dtype=float)


def toy_matrices(n=24):
    rng = np.random.default_rng(77)
    x = rng.normal(size=(n, 4))
    x[:, 0] = np.arange(n)
    y = np.column_stack([2 * x[:, j % 4] + rng.normal(size=n) for j in range(5)])
    return x, y


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_generator_is_reproducible_and_independent(self):
        a = generate(self.root / "a", n=24, seed=8)
        b = generate(self.root / "b", n=24, seed=8)
        c = generate(self.root / "c", n=24, seed=9)
        frame, _ = load(a)
        self.assertEqual((a / "fictional_interviews.csv").read_bytes(), (b / "fictional_interviews.csv").read_bytes())
        self.assertNotEqual((a / "fictional_interviews.csv").read_bytes(), (c / "fictional_interviews.csv").read_bytes())
        self.assertEqual(frame["ID"].nunique(), 24)
        self.assertTrue(frame["Transcript"].str.startswith("Fictional portfolio scenario.").all())

    def test_generator_refuses_overwrite(self):
        target = generate(self.root / "a", n=24)
        original = (target / "fictional_interviews.csv").read_bytes()
        with self.assertRaises(FileExistsError):
            generate(target, n=24)
        self.assertEqual((target / "fictional_interviews.csv").read_bytes(), original)

    def test_loader_rejects_modified_input_and_missing_manifest(self):
        target = generate(self.root / "a", n=24)
        with (target / "fictional_interviews.csv").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "hash"):
            load(target)
        (target / "manifest.json").unlink()
        with self.assertRaises(FileNotFoundError):
            load(target)

    def test_duplicate_case_ids_are_rejected(self):
        frame, _ = load(generate(self.root / "a", n=24))
        frame.loc[1, "ID"] = frame.loc[0, "ID"]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_frame(frame)

    def test_invalid_text_and_targets_are_rejected(self):
        frame, _ = load(generate(self.root / "a", n=24))
        for column, value in (("Transcript", "  "), ("TBFI_N", np.inf), ("TBFI_E", -1)):
            changed = frame.copy()
            changed.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate_frame(changed)

    def test_chunking_respects_token_limit_and_preserves_words(self):
        encoder = FakeEncoder()
        text = " ".join("word" + str(i) for i in range(45))
        chunks = chunk_text_for_encoder(text, encoder, encoder.max_seq_length)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(" ".join(chunks), text)
        self.assertTrue(all(token_count(encoder, c) <= encoder.max_seq_length for c in chunks))
        self.assertEqual(encoder.tokenizer.model_max_length, 12)

    def test_pooling_and_aggregate_encoding_reports(self):
        np.testing.assert_equal(pool_embeddings(np.array([[1, 2], [3, 0]]), "mean"), [2, 1])
        np.testing.assert_equal(pool_embeddings(np.array([[1, 2], [3, 0]]), "max"), [3, 2])
        x, report = encode_documents(["Fictional short account.", " ".join(["fictional"] * 35)], FakeEncoder())
        self.assertEqual(x.shape, (2, 3))
        self.assertEqual(len(report), 1)
        self.assertEqual(report.loc[0, "n_cases"], 2)
        self.assertGreater(report.loc[0, "total_chunks"], 2)
        self.assertNotIn("Transcript", report.columns)

    def test_overlong_retokenized_chunk_is_rejected(self):
        class ExpandingTokenizer(FakeTokenizer):
            def decode(self, tokens, **kwargs):
                return " ".join(["expanded"] * 50)
        encoder = FakeEncoder()
        encoder.tokenizer = ExpandingTokenizer()
        with self.assertRaisesRegex(ValueError, "silent truncation"):
            encode_documents([" ".join(["invented"] * 40)], encoder)

    def test_nested_cv_reports_shared_folds_and_consistent_aggregates(self):
        x, y = toy_matrices()
        summary, detail, _ = evaluate(x, y, Settings(outer_folds=3, inner_folds=2, repeats=2))
        self.assertEqual(len(detail), 5 * 3 * 2)
        self.assertEqual(len(summary), 5)
        for trait in summary["trait"]:
            actual = summary.loc[summary["trait"] == trait, "model_mae_mean"].iloc[0]
            self.assertAlmostEqual(actual, detail.loc[detail["trait"] == trait, "model_mae"].mean())
        self.assertTrue((detail.groupby(["repeat", "fold"]).size() == 5).all())

    def test_preprocessing_fits_only_inside_current_outer_training_set(self):
        x, y = toy_matrices()
        original_search_fit, original_scale_fit = GridSearchCV.fit, StandardScaler.fit
        context, sizes = {}, []

        def search_fit(search, features, target, **kwargs):
            context["ids"] = set(features[:, 0])
            try:
                return original_search_fit(search, features, target, **kwargs)
            finally:
                context.clear()

        def scaler_fit(scaler, features, target=None, **kwargs):
            self.assertLess(len(features), len(x))
            self.assertTrue(set(features[:, 0]).issubset(context["ids"]))
            sizes.append(len(features))
            return original_scale_fit(scaler, features, target, **kwargs)

        with patch.object(GridSearchCV, "fit", search_fit), patch.object(StandardScaler, "fit", scaler_fit):
            evaluate(x, y, Settings(outer_folds=3, inner_folds=2))
        self.assertIn(8, sizes)   # inner training
        self.assertIn(16, sizes)  # outer-training refit
        self.assertNotIn(24, sizes)

    def test_pca_limit_uses_smallest_inner_training_fold(self):
        x, y = toy_matrices(12)
        x = np.column_stack([x, x])
        with self.assertRaisesRegex(ValueError, "inner training"):
            evaluate(x, y, Settings(outer_folds=3, inner_folds=3, pca_components=6))

    def test_classification_uses_training_median(self):
        auc, f1 = classification_scores(np.array([0, 1, 2]), np.array([0, 1, 2]), np.array([0, 1, 2]))
        self.assertEqual((auc, f1), (1, 1))
        auc, f1 = classification_scores(np.array([0, 1, 2]), np.array([8, 9]), np.array([7, 8]))
        self.assertTrue(np.isnan(auc) and np.isnan(f1))

    def test_invalid_cv_settings_and_nonfinite_embeddings_stop(self):
        x, y = toy_matrices()
        with self.assertRaises(ValueError):
            evaluate(x, y, Settings(inner_folds=100))
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            evaluate(x, y)

    def test_cli_refuses_existing_output_before_model_or_input_access(self):
        out = self.root / "existing"
        out.mkdir()
        with self.assertRaises(FileExistsError):
            main(["run", "--data-dir", str(self.root / "missing"), "--out", str(out)])


if __name__ == "__main__":
    unittest.main()
