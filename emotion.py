"""Load and use the same fitted pipeline for all predictions."""
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent


def load_pipeline(path=ROOT / "emotion_pipeline.joblib"):
    # Load only the trusted artifact produced by this project's training script.
    return joblib.load(path)


def predict_emotion(pipeline, text):
    text = text.strip()
    if not text:
        raise ValueError("Enter some text first.")
    if len(text) > 5000:
        raise ValueError("Please keep the text below 5,000 characters.")
    features = pipeline.named_steps["tfidf"].transform([text])
    if features.nnz == 0:
        raise ValueError("No known words found. Try a clearer English sentence.")
    classifier = pipeline.named_steps["classifier"]
    probabilities = classifier.predict_proba(features)[0]
    scores = dict(zip(classifier.classes_, probabilities.tolist()))
    return max(scores, key=scores.get), scores
