# NLP Emotion Detection

A reproducible six-class English text classifier using TF-IDF and logistic regression, with a local Streamlit interface.

**87.8% held-out accuracy · 0.847 macro F1 · 3,188 held-out examples**

Predicts **anger, fear, joy, love, sadness,** or **surprise** based on text. This is an educational NLP model, not a psychological assessment or a reliable way to determine someone's actual feelings.

## Quick start

```bash
git clone https://github.com/Solcronton/NLP-using-ML.git
cd NLP-using-ML
python -m venv .venv
```

Activate the environment (Windows PowerShell: `.\.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`). Python 3.14 was used for the recorded experiment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The bundled model was trained by this repository's script. No API keys, NLTK downloads, or internet access are needed for prediction after installation. Do not load joblib artifacts from untrusted sources.

To reproduce training and run automated checks:

```bash
python train.py
python -m unittest -v test_emotion
```

## Dataset and evaluation

The original repository contains a 16,000-row semicolon-delimited file (`train.txt`). Its first rows and class labels match the [DAIR.AI Emotion training split](https://huggingface.co/datasets/dair-ai/emotion/viewer/split/train); the exact original download source was not documented. The [upstream dataset card](https://huggingface.co/datasets/dair-ai/emotion) lists the license as **other**; review the source terms before reuse or redistribution. No new raw data has been added.

Before splitting, the script groups equivalent text using Unicode normalization, case folding, and whitespace normalization. It excludes 60 examples from 30 groups with conflicting emotion labels and removes one other duplicate (15,939 unique consistent examples). The stratified 60/20/20 split uses seed 42: 9,563 training, 3,188 validation, and 3,188 held-out test examples. No normalized text is shared between partitions; near-duplicates or shared authors are not ruled out. This is an internal held-out split, not an independent external benchmark.

| Emotion | Cleaned examples | Test support | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|
| Anger | 2,152 | 430 | 0.858 | 0.886 | 0.872 |
| Fear | 1,926 | 385 | 0.847 | 0.860 | 0.853 |
| Joy | 5,345 | 1,069 | 0.904 | 0.898 | 0.901 |
| Love | 1,289 | 258 | 0.761 | 0.826 | 0.792 |
| Sadness | 4,662 | 933 | 0.923 | 0.889 | 0.906 |
| Surprise | 565 | 113 | 0.761 | 0.761 | 0.761 |

All models use TF-IDF word unigrams and bigrams, with no stopword removal. The vectorizer is fitted only on training examples in each fit. Class labels are saved directly in the model, rather than mapped using dataset row order.

### Validation model selection

| Candidate | Accuracy | Macro F1 |
|---|---:|---:|
| Multinomial Naive Bayes | 63.6% | 0.375 |
| Logistic regression | 82.2% | 0.743 |
| Class-balanced logistic regression | **86.0%** | **0.826** |

The balanced logistic regression was selected by validation macro-F1 and refit on the training plus validation partition (12,751 examples). The final test metrics were:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Majority-class baseline | 33.5% | 0.084 |
| Selected pipeline | **87.8%** | **0.847** |

Weighted F1: 0.879. See [metrics.json](metrics.json) for the complete class report, confusion matrix, data SHA-256 normalized to UTF-8 with LF line endings (portable across Windows and Linux), split counts, and version. Joy and love are frequently confused (53 joy examples predicted love and 33 love examples predicted joy). Surprise has the smallest class support and lowest F1. These results reflect this specific dataset and evaluation only.

## How it works

```text
Raw text -> TF-IDF vectorizer -> trained classifier -> predicted label + class scores
```

The app and notebook use the same saved scikit-learn pipeline. Negation and contractions are not intentionally removed, although the classifier may still misunderstand them. Empty, punctuation-only, and entirely unknown text is rejected rather than assigned an arbitrary label. Class scores are uncalibrated model estimates, not confidence guarantees.

## Repository structure

- `app.py`: Streamlit interface, with clear/reset, text validation, and score chart
- `emotion.py`: reusable loading and prediction helpers
- `train.py`: dataset audit, stratified splitting, training and evaluation
- `emotion_pipeline.joblib`: fitted TF-IDF and classifier artifact
- `metrics.json`: reproducible experiment report
- `NLP.ipynb`: walkthrough using the shared workflow
- `test_emotion.py`: six regression tests including Streamlit interaction
- `requirements.txt`: pinned runtime dependencies
- `train.txt`: original bundled data

## Limitations and next steps

English-language, single-label classification; mixed emotions, sarcasm, negation, multilingual text and domain shifts can produce incorrect results. The model has not been calibrated or evaluated for demographic bias, user profiling, or mental health decisions. Avoid using it for such purposes. Useful follow-up work includes an appropriately licensed independent test dataset, calibration, and comparison with a compact transformer model.

## Author

Harshith Chitluri · [GitHub](https://github.com/Solcronton).
