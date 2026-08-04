"""
Emotion Detection App
----------------------
Streamlit UI for the TF-IDF + Logistic Regression text-emotion classifier
trained in NLP.ipynb (model.pkl + tfidf_vectorizer.pkl).

Run with:
    streamlit run app.py
"""

import string

import joblib
import nltk
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# Page config (must be the first Streamlit call)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Emotion Detector",
    page_icon="🎭",
    layout="centered",
)

# ------------------------------------------------------------------
# One-time NLTK setup (stopwords + tokenizer data)
# ------------------------------------------------------------------
@st.cache_resource
def setup_nltk():
    for pkg in ["punkt", "punkt_tab", "stopwords"]:
        try:
            nltk.data.find(
                f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}"
            )
        except LookupError:
            nltk.download(pkg, quiet=True)
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


STOP_WORDS = setup_nltk()

# ------------------------------------------------------------------
# Load model + vectorizer (cached so they only load once)
# ------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_artifacts()

# Label mapping used during training (order of first appearance in train.txt)
EMOTION_LABELS = {
    0: "sadness",
    1: "anger",
    2: "love",
    3: "surprise",
    4: "fear",
    5: "joy",
}

EMOTION_EMOJI = {
    "sadness": "😢",
    "anger": "😠",
    "love": "❤️",
    "surprise": "😲",
    "fear": "😨",
    "joy": "😄",
}

EMOTION_COLOR = {
    "sadness": "#5B8FB9",
    "anger": "#E4572E",
    "love": "#E75480",
    "surprise": "#F6C90E",
    "fear": "#7D5BA6",
    "joy": "#3AAA35",
}


# ------------------------------------------------------------------
# Preprocessing - must exactly mirror the training notebook
# ------------------------------------------------------------------
def remove_punctuation(text: str) -> str:
    return text.translate(str.maketrans("", "", string.punctuation))


def remove_numbers(text: str) -> str:
    return "".join(ch for ch in text if not ch.isdigit())


def remove_non_ascii(text: str) -> str:
    return "".join(ch for ch in text if ch.isascii())


def remove_stopwords(text: str) -> str:
    from nltk.tokenize import word_tokenize

    tokens = word_tokenize(text)
    return " ".join(tok for tok in tokens if tok not in STOP_WORDS)


def preprocess(text: str) -> str:
    text = text.lower()
    text = remove_punctuation(text)
    text = remove_numbers(text)
    text = remove_non_ascii(text)
    text = remove_stopwords(text)
    return text


def predict_emotion(raw_text: str):
    cleaned = preprocess(raw_text)
    vec = vectorizer.transform([cleaned])
    pred_id = model.predict(vec)[0]
    label = EMOTION_LABELS.get(pred_id, str(pred_id))

    probs = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        probs = {
            EMOTION_LABELS.get(cls, str(cls)): p
            for cls, p in zip(model.classes_, proba)
        }
    return label, probs, cleaned


# ------------------------------------------------------------------
# UI
# ------------------------------------------------------------------
st.title("🎭 Text Emotion Detector")
st.write(
    "Type a sentence and the model will predict the emotion behind it "
    "(sadness, anger, love, surprise, fear, or joy)."
)

with st.expander("ℹ️ About this app"):
    st.write(
        "This app uses a **TF-IDF vectorizer + Logistic Regression** model "
        "trained on ~16,000 labeled sentences. Text is lowercased, "
        "stripped of punctuation, numbers, and non-ASCII characters, "
        "and stopwords are removed before prediction — the same "
        "pipeline used during training."
    )

text_input = st.text_area(
    "Enter your text",
    height=120,
    placeholder="e.g. I can't believe how happy I feel today!",
)

col1, col2 = st.columns([1, 1])
with col1:
    predict_clicked = st.button("🔍 Detect Emotion", use_container_width=True)
with col2:
    clear_clicked = st.button("🗑️ Clear", use_container_width=True)

if clear_clicked:
    st.rerun()

if predict_clicked:
    if not text_input.strip():
        st.warning("Please enter some text first.")
    else:
        label, probs, cleaned = predict_emotion(text_input)
        emoji = EMOTION_EMOJI.get(label, "")
        color = EMOTION_COLOR.get(label, "#333333")

        st.markdown("### Result")
        st.markdown(
            f"""
            <div style="
                padding: 1.2rem;
                border-radius: 0.75rem;
                background-color: {color}22;
                border: 2px solid {color};
                text-align: center;
                margin-bottom: 1rem;
            ">
                <span style="font-size: 2.5rem;">{emoji}</span><br>
                <span style="font-size: 1.5rem; font-weight: 700; color: {color};">
                    {label.upper()}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if probs:
            st.markdown("#### Confidence by emotion")
            probs_df = (
                pd.DataFrame(
                    {"emotion": list(probs.keys()), "confidence": list(probs.values())}
                )
                .sort_values("confidence", ascending=False)
                .reset_index(drop=True)
            )
            st.bar_chart(probs_df.set_index("emotion"))
            st.dataframe(
                probs_df.style.format({"confidence": "{:.1%}"}),
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("🔬 See preprocessed text used by the model"):
            st.code(cleaned if cleaned else "(empty after preprocessing)")

st.markdown("---")
st.caption("Built with Streamlit • TF-IDF + Logistic Regression")
