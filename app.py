"""Streamlit demo for the six-class text emotion classifier."""
import json

import pandas as pd
import streamlit as st

from emotion import ROOT, load_pipeline, predict_emotion

st.set_page_config(page_title="Text Emotion Detector", page_icon="💬", layout="centered")
st.title("💬 Text Emotion Detector")
st.write("Explore how a text classifier predicts one of six emotion labels.")
st.caption("Educational demonstration of expressed emotion in English text; not an assessment of a person's feelings or mental health.")


@st.cache_resource
def model():
    return load_pipeline()


def clear():
    st.session_state["sentence"] = ""


try:
    pipeline = model()
except (OSError, ValueError, ImportError) as exc:
    st.error("Model unavailable. Run python train.py in the project directory with the pinned dependencies.")
    st.stop()

sentence = st.text_area("Enter your text", key="sentence", height=120, max_chars=5000,
                        placeholder="e.g. I feel delighted about my new project!")
left, right = st.columns(2)
detect = left.button("Detect emotion", type="primary", width="stretch")
right.button("Clear", on_click=clear, width="stretch")

if detect:
    try:
        label, scores = predict_emotion(pipeline, sentence)
    except ValueError as exc:
        st.warning(str(exc))
    else:
        st.success(f"Predicted label: {label.title()}")
        table = pd.DataFrame({"emotion": list(scores), "model score": list(scores.values())})
        table = table.sort_values("model score", ascending=False)
        st.bar_chart(table.set_index("emotion"))
        st.dataframe(table.style.format({"model score": "{:.1%}"}), hide_index=True)
        st.caption("Scores are the model's estimated class probabilities, not calibrated certainty. Mixed emotions, sarcasm, negation and unfamiliar language can be misclassified.")

with st.expander("Model and held-out evaluation"):
    report = ROOT / "metrics.json"
    if report.exists():
        info = json.loads(report.read_text(encoding="utf-8"))
        a, b = st.columns(2)
        a.metric("Accuracy", f"{info['test']['accuracy']:.1%}")
        b.metric("Macro F1", f"{info['test']['macro_f1']:.3f}")
        st.write(f"Evaluated on {info['splits']['test']:,} held-out examples from the bundled dataset.")
        st.caption("This is not an independent external benchmark.")
    st.write("TF-IDF word unigrams and bigrams with a classifier selected on validation macro-F1. No NLTK downloads or external API calls.")
