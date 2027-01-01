"""Train and evaluate a reproducible six-class text emotion classifier."""
import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
LABELS = ["anger", "fear", "joy", "love", "sadness", "surprise"]
SEED = 42


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load_dataset(path):
    rows = []
    source_text = path.read_text(encoding="utf-8-sig")
    for line_number, line in enumerate(source_text.splitlines(), 1):
        text, sep, label = line.rpartition(";")
        label = label.strip()
        if not sep or not canonical(text) or label not in LABELS:
            raise ValueError(f"Invalid row {line_number}")
        rows.append((text, label, canonical(text)))
    df = pd.DataFrame(rows, columns=["text", "label", "key"])
    counts = df.groupby("key")["label"].nunique()
    conflicts = set(counts[counts > 1].index)
    clean = df[~df.key.isin(conflicts)].drop_duplicates("key").reset_index(drop=True)
    audit = {"raw_rows": len(df), "unique_examples": len(clean),
             "conflicting_groups": len(conflicts),
             "conflicting_rows_removed": int(df.key.isin(conflicts).sum()),
             "duplicate_rows_removed": len(df)-len(clean)-int(df.key.isin(conflicts).sum()),
             "class_counts": clean.label.value_counts().sort_index().to_dict(),
             "sha256_normalized_lf": hashlib.sha256(source_text.encode("utf-8")).hexdigest()}
    return clean, audit


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                  token_pattern=r"(?u)\b\w[\w'’]*\b")),
        ("classifier", classifier),
    ])


def train(path=ROOT / "train.txt", output=ROOT):
    data, audit = load_dataset(path)
    dev, test = train_test_split(data, test_size=.20, stratify=data.label, random_state=SEED)
    train_set, validation = train_test_split(dev, test_size=.25, stratify=dev.label, random_state=SEED)
    assert not set(dev.key) & set(test.key)
    assert not set(train_set.key) & set(validation.key)
    candidates = {
        "tfidf_naive_bayes": MultinomialNB(alpha=.5),
        "tfidf_logistic": LogisticRegression(C=4, max_iter=1000, random_state=SEED, solver="lbfgs"),
        "tfidf_logistic_balanced": LogisticRegression(C=4, max_iter=1000, random_state=SEED,
                                                     class_weight="balanced", solver="lbfgs"),
    }
    scores = {}
    for name, classifier in candidates.items():
        pipe = make_pipeline(classifier)
        pipe.fit(train_set.text, train_set.label)
        pred = pipe.predict(validation.text)
        scores[name] = {"accuracy": accuracy_score(validation.label, pred),
                        "macro_f1": f1_score(validation.label, pred, average="macro")}
        print(name, scores[name], flush=True)
    best = max(scores, key=lambda name: scores[name]["macro_f1"])
    model = make_pipeline(candidates[best])
    model.fit(dev.text, dev.label)
    pred = model.predict(test.text)
    baseline = DummyClassifier(strategy="most_frequent").fit(dev.text, dev.label).predict(test.text)
    metrics = {
        "dataset": audit, "seed": SEED, "sklearn": sklearn.__version__,
        "splits": {"train": len(train_set), "validation": len(validation),
                   "refit_train_validation": len(dev), "test": len(test)},
        "validation_models": scores, "selected_model": best,
        "test": {"accuracy": accuracy_score(test.label, pred),
                 "macro_f1": f1_score(test.label, pred, average="macro"),
                 "weighted_f1": f1_score(test.label, pred, average="weighted"),
                 "majority_baseline_accuracy": accuracy_score(test.label, baseline),
                 "majority_baseline_macro_f1": f1_score(test.label, baseline, average="macro"),
                 "per_class": classification_report(test.label, pred, labels=LABELS,
                                                     output_dict=True, zero_division=0),
                 "confusion_matrix": confusion_matrix(test.label, pred, labels=LABELS).tolist(),
                 "labels": LABELS},
    }
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "emotion_pipeline.joblib", compress=3)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("Held-out metrics:", {k: metrics["test"][k] for k in ("accuracy", "macro_f1", "weighted_f1")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "train.txt")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    train(args.data, args.output)
