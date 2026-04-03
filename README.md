# Fake News Detection using Machine Learning & NLP

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-2.3-green.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)
![Accuracy](https://img.shields.io/badge/Accuracy-85%25+-brightgreen.svg)

A machine learning–based system to detect fake news articles using Natural Language Processing (NLP) and supervised learning techniques. The system learns textual patterns and linguistic indicators that commonly appear in fabricated news articles and provides real-time predictions through a Flask web interface.

---

## Features

- **Multiple ML Models**: Logistic Regression, Naive Bayes, Random Forest with cross-validation model selection
- **NLP Pipeline**: TF-IDF vectorization with bigrams, stopword removal, text cleaning
- **85%+ Accuracy**: Achieved on held-out test set
- **Flask REST API**: `POST /predict` endpoint returning prediction + confidence score
- **Responsive UI**: Modern Bootstrap 5 frontend with animated confidence bar
- **Model Evaluation**: Confusion matrix, ROC-AUC curve, feature importance charts
- **Unit Tests**: Comprehensive pytest coverage for preprocessing and prediction

---

## Project Structure

```
fake-news-detection/
├── data/
│   ├── news_dataset.csv          # Labeled real/fake news samples
│   └── processed/                # Intermediate processing outputs
├── models/
│   ├── fake_news_classifier.pkl  # Trained model
│   └── tfidf_vectorizer.pkl      # Fitted TF-IDF vectorizer
├── notebooks/
│   └── model_training.ipynb      # Exploratory analysis notebook
├── app/
│   ├── __init__.py
│   ├── app.py                    # Flask application factory
│   ├── routes.py                 # Route handlers & API endpoints
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html
│   │   └── result.html
│   ├── static/
│   │   ├── css/style.css
│   │   └── js/script.js
│   └── utils/
│       ├── __init__.py
│       ├── preprocess.py         # TextPreprocessor class
│       └── predictor.py          # NewsPredictor class
├── src/
│   ├── __init__.py
│   ├── config.py                 # Centralized configuration
│   ├── train_model.py            # Model training script
│   └── evaluate_model.py         # Evaluation & visualizations
├── tests/
│   ├── __init__.py
│   ├── test_preprocess.py
│   └── test_model.py
├── requirements.txt
├── setup.py
└── README.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/anushritadey05/fake-news-detection.git
cd fake-news-detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python src/train_model.py
```

This will:
- Load and preprocess `data/news_dataset.csv`
- Train Logistic Regression, Naive Bayes, and Random Forest models with 5-fold cross-validation
- Save the best model to `models/fake_news_classifier.pkl`
- Save the fitted vectorizer to `models/tfidf_vectorizer.pkl`

### 5. (Optional) Evaluate the model

```bash
python src/evaluate_model.py
```

Generates:
- `models/confusion_matrix.png`
- `models/roc_curve.png`
- `models/feature_importance.png`

### 6. Run the Flask web app

```bash
python -m app.app
```

Open your browser at **http://localhost:5000**

---

## API Documentation

### `POST /predict`

Classify a news article as real or fake.

**Request**

```json
{
  "text": "Scientists discover new vaccine that prevents disease in clinical trials."
}
```

**Response (200)**

```json
{
  "prediction": "REAL",
  "label": "Real News",
  "confidence": 0.9234,
  "probabilities": {
    "FAKE": 0.0766,
    "REAL": 0.9234
  }
}
```

**Error Response (400)**

```json
{
  "error": "No text provided. Please enter a news article."
}
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

Make sure the model is trained before running `test_model.py`.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Flask | Web framework & REST API |
| scikit-learn | ML algorithms & TF-IDF vectorization |
| pandas | Data loading & manipulation |
| numpy | Numerical operations |
| nltk | NLP preprocessing & stopwords |
| matplotlib / seaborn | Data visualization |
| joblib | Model serialization |
| python-dotenv | Environment configuration |
| Bootstrap 5 | Frontend UI framework |

---

## Model Performance

Training uses 5-fold stratified cross-validation to select the best model. Typical results on the included dataset:

| Model | CV Accuracy |
|---|---|
| Logistic Regression | ~90% |
| Naive Bayes | ~85% |
| Random Forest | ~88% |

---

## Keywords

Fake News Detection · Machine Learning · NLP · Flask · Text Classification · TF-IDF · scikit-learn · Python
