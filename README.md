#  🎭 NLP Emotion Detection using TF-IDF & Logistic Regression

A Machine Learning-based **Natural Language Processing (NLP)** project that predicts the emotion expressed in a sentence using **TF-IDF Vectorization** and **Logistic Regression**. The application features an interactive **Streamlit** web interface for real-time emotion detection.

---

## 📌 Project Overview

This project classifies user-entered text into one of the following emotions:

* 😢 Sadness
* 😠 Anger
* ❤️ Love
* 😲 Surprise
* 😨 Fear
* 😄 Joy

The model is trained on approximately **16,000 labeled text samples** and follows the same preprocessing pipeline during both training and prediction to ensure consistent results.

---

## 🚀 Features

* 🎭 Detects emotions from user text
* 🧹 Automatic text preprocessing
* 📊 Displays prediction confidence for each emotion
* 📈 Interactive confidence chart
* 💻 Modern Streamlit web interface
* ⚡ Fast real-time predictions
* 🧠 Uses a trained Machine Learning model

---

## 🛠 Technologies Used

* Python
* Streamlit
* Scikit-learn
* NLTK
* Pandas
* NumPy
* Joblib

---

## 📂 Project Structure

```text
Emotion-Detection/
│
├── app.py                     # Streamlit application
├── NLP.ipynb                  # Model training notebook
├── model.pkl                  # Trained Logistic Regression model
├── tfidf_vectorizer.pkl       # TF-IDF Vectorizer
├── requirements.txt
├── README.md
└── Dataset/
```

---

## 🔄 Workflow

1. User enters a sentence.
2. Text preprocessing:

   * Convert to lowercase
   * Remove punctuation
   * Remove numbers
   * Remove non-ASCII characters
   * Remove stopwords
3. TF-IDF converts text into numerical features.
4. Logistic Regression predicts the emotion.
5. Streamlit displays:

   * Predicted emotion
   * Confidence scores
   * Confidence chart

---

## 🧹 Text Preprocessing

The preprocessing pipeline includes:

* Lowercase conversion
* Punctuation removal
* Number removal
* Non-ASCII character removal
* Stopword removal using NLTK
* Tokenization

---

## 🧠 Machine Learning Model

**Algorithm:** Logistic Regression

**Feature Extraction:** TF-IDF Vectorization

### Predicted Classes

| Label | Emotion  |
| ----- | -------- |
| 0     | Sadness  |
| 1     | Anger    |
| 2     | Love     |
| 3     | Surprise |
| 4     | Fear     |
| 5     | Joy      |

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Emotion-Detection.git
```

Move into the project directory:

```bash
cd Emotion-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will automatically open in your browser.

---

## 📸 Application Preview

The Streamlit application provides:

* Text input area
* Emotion prediction button
* Colorful prediction card
* Emotion confidence chart
* Preprocessed text viewer

---

## 📊 Example

**Input**

```text
I am extremely happy today because I got my dream job!
```

**Prediction**

```text
Emotion: Joy 😄
```

---

## 📈 Future Improvements

* Deep Learning models (LSTM/BiLSTM)
* BERT or RoBERTa transformer models
* Multi-language emotion detection
* Speech emotion recognition
* REST API deployment
* Docker support
* Cloud deployment (AWS, Azure, GCP)

---

## 👨‍💻 Author

**Harshith Chitluri**

AI & Machine Learning Enthusiast

GitHub: https://github.com/your-username

LinkedIn: https://linkedin.com/in/your-profile

---

## ⭐ If you found this project useful

Please consider giving this repository a ⭐ on GitHub!

It motivates me to build more AI and Machine Learning projects.
