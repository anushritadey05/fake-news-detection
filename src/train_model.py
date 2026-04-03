import logging
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
import joblib

from src.config import Config
from app.utils.preprocess import TextPreprocessor

logging.basicConfig(level=Config.LOG_LEVEL, format=Config.LOG_FORMAT)
logger = logging.getLogger(__name__)


def load_data(path=Config.DATASET_PATH):
    df = pd.read_csv(path)
    logger.info("Loaded %d rows from %s", len(df), path)
    df = df.dropna(subset=["text", "label"])
    df["combined"] = df["title"].fillna("") + " " + df["text"].fillna("")
    return df


def preprocess_data(df):
    preprocessor = TextPreprocessor()
    df["processed_text"] = df["combined"].apply(preprocessor.preprocess)
    return df


def vectorize(train_texts, test_texts):
    vectorizer = TfidfVectorizer(
        max_features=Config.MAX_FEATURES,
        ngram_range=Config.NGRAM_RANGE,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return X_train, X_test, vectorizer


def train_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=Config.RANDOM_STATE),
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=Config.RANDOM_STATE),
    }
    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        model.fit(X_train, y_train)
        results[name] = {"model": model, "cv_mean": scores.mean(), "cv_std": scores.std()}
        logger.info("%s  CV Accuracy: %.4f (+/- %.4f)", name, scores.mean(), scores.std())
    return results


def select_best_model(results, X_test, y_test):
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    best = results[best_name]
    preds = best["model"].predict(X_test)
    acc = accuracy_score(y_test, preds)
    logger.info("Best model: %s  Test Accuracy: %.4f", best_name, acc)
    print(f"\n=== Best Model: {best_name} ===")
    print(f"Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))
    return best_name, best["model"]


def save_artifacts(model, vectorizer):
    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, Config.MODEL_PATH)
    joblib.dump(vectorizer, Config.VECTORIZER_PATH)
    logger.info("Model saved to %s", Config.MODEL_PATH)
    logger.info("Vectorizer saved to %s", Config.VECTORIZER_PATH)


def main():
    df = load_data()
    df = preprocess_data(df)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["processed_text"],
        df["label"],
        test_size=Config.TEST_SIZE,
        random_state=Config.RANDOM_STATE,
        stratify=df["label"],
    )

    X_train, X_test, vectorizer = vectorize(X_train_raw, X_test_raw)
    results = train_models(X_train, y_train)
    best_name, best_model = select_best_model(results, X_test, y_test)
    save_artifacts(best_model, vectorizer)
    print("\nTraining complete! Model artifacts saved.")


if __name__ == "__main__":
    main()
