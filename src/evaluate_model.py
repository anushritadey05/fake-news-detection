import logging
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    accuracy_score,
)
import joblib

from src.config import Config
from app.utils.preprocess import TextPreprocessor
from sklearn.model_selection import train_test_split

logging.basicConfig(level=Config.LOG_LEVEL, format=Config.LOG_FORMAT)
logger = logging.getLogger(__name__)


def load_artifacts():
    model = joblib.load(Config.MODEL_PATH)
    vectorizer = joblib.load(Config.VECTORIZER_PATH)
    return model, vectorizer


def evaluate(model, vectorizer):
    df = pd.read_csv(Config.DATASET_PATH).dropna(subset=["text", "label"])
    df["combined"] = df["title"].fillna("") + " " + df["text"].fillna("")
    preprocessor = TextPreprocessor()
    df["processed_text"] = df["combined"].apply(preprocessor.preprocess)

    _, X_test_raw, _, y_test = train_test_split(
        df["processed_text"],
        df["label"],
        test_size=Config.TEST_SIZE,
        random_state=Config.RANDOM_STATE,
        stratify=df["label"],
    )

    X_test = vectorizer.transform(X_test_raw)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}\n")
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    cm_path = Config.MODELS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    logger.info("Confusion matrix saved to %s", cm_path)

    # ROC curve (binary)
    classes = list(model.classes_)
    if "REAL" in classes:
        real_idx = classes.index("REAL")
        y_score = y_proba[:, real_idx]
        y_bin = (y_test == "REAL").astype(int)
        fpr, tpr, _ = roc_curve(y_bin, y_score)
        auc = roc_auc_score(y_bin, y_score)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.tight_layout()
        roc_path = Config.MODELS_DIR / "roc_curve.png"
        plt.savefig(roc_path)
        plt.close()
        logger.info("ROC curve saved to %s", roc_path)

    # Feature importance (if available)
    if hasattr(model, "feature_importances_"):
        feature_names = vectorizer.get_feature_names_out()
        importances = model.feature_importances_
        top_n = 20
        indices = importances.argsort()[-top_n:]
        plt.figure(figsize=(8, 6))
        plt.barh(range(top_n), importances[indices])
        plt.yticks(range(top_n), feature_names[indices])
        plt.title("Top Feature Importances")
        plt.tight_layout()
        fi_path = Config.MODELS_DIR / "feature_importance.png"
        plt.savefig(fi_path)
        plt.close()
        logger.info("Feature importance plot saved to %s", fi_path)
    elif hasattr(model, "coef_"):
        feature_names = vectorizer.get_feature_names_out()
        coef = model.coef_[0]
        top_n = 20
        top_fake = coef.argsort()[:top_n]
        top_real = coef.argsort()[-top_n:]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].barh(range(top_n), coef[top_fake])
        axes[0].set_yticks(range(top_n))
        axes[0].set_yticklabels(feature_names[top_fake])
        axes[0].set_title("Top FAKE indicators")
        axes[1].barh(range(top_n), coef[top_real])
        axes[1].set_yticks(range(top_n))
        axes[1].set_yticklabels(feature_names[top_real])
        axes[1].set_title("Top REAL indicators")
        plt.tight_layout()
        fi_path = Config.MODELS_DIR / "feature_importance.png"
        plt.savefig(fi_path)
        plt.close()
        logger.info("Feature coefficients plot saved to %s", fi_path)


if __name__ == "__main__":
    model, vectorizer = load_artifacts()
    evaluate(model, vectorizer)
