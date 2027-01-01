import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from emotion import ROOT, load_pipeline, predict_emotion
from train import LABELS, load_dataset


class EmotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = load_pipeline()

    def test_labels_probabilities_and_sample(self):
        label, scores = predict_emotion(self.pipeline, "I feel delighted and happy")
        self.assertIn(label, LABELS)
        self.assertEqual(set(scores), set(LABELS))
        self.assertTrue(math.isclose(sum(scores.values()), 1, rel_tol=1e-8))
        self.assertTrue(all(0 <= p <= 1 for p in scores.values()))

    def test_negation_is_retained(self):
        analyzer = self.pipeline.named_steps["tfidf"].build_analyzer()
        self.assertIn("not", analyzer("I am not happy"))
        self.assertIn("not happy", analyzer("I am not happy"))

    def test_bad_input(self):
        for text in ("", "  ", "zzzzqxxxyyyy", "!" * 20, "a" * 5001):
            with self.subTest(text=text[:30]), self.assertRaises(ValueError):
                predict_emotion(self.pipeline, text)

    def test_dedup_and_metrics(self):
        data, audit = load_dataset(ROOT / "train.txt")
        self.assertTrue(data.key.is_unique)
        result = json.loads((ROOT / "metrics.json").read_text())
        self.assertEqual(result["dataset"]["sha256_normalized_lf"], audit["sha256_normalized_lf"])
        self.assertEqual(result["splits"]["refit_train_validation"] + result["splits"]["test"], len(data))
        self.assertEqual(sum(sum(row) for row in result["test"]["confusion_matrix"]), result["splits"]["test"])
        self.assertGreater(result["test"]["macro_f1"], result["test"]["majority_baseline_macro_f1"])

    def test_cross_platform_dataset_digest(self):
        with TemporaryDirectory() as temp:
            unix = Path(temp) / "lf.txt"
            windows = Path(temp) / "crlf.txt"
            unix.write_bytes(b"i feel happy;joy\ni feel sad;sadness\n")
            windows.write_bytes(b"i feel happy;joy\r\ni feel sad;sadness\r\n")
            _, first = load_dataset(unix)
            _, second = load_dataset(windows)
            self.assertEqual(first["sha256_normalized_lf"], second["sha256_normalized_lf"])

    def test_streamlit(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
        self.assertFalse(at.exception)
        at.text_area[0].set_value("I am so happy today")
        at.button[0].click().run(timeout=30)
        self.assertFalse(at.exception)
        self.assertTrue(at.success)
        at.button[1].click().run(timeout=30)
        self.assertEqual(at.text_area[0].value, "")


if __name__ == "__main__":
    unittest.main()
