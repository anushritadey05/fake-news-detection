import logging
import joblib
from pathlib import Path
from src.config import Config
from app.utils.preprocess import TextPreprocessor

logger = logging.getLogger(__name__)

_preprocessor = TextPreprocessor()


class NewsPredictor:
    """Loads a trained model and vectorizer to predict fake vs real news."""

    def __init__(self,
                 model_path: Path = Config.MODEL_PATH,
                 vectorizer_path: Path = Config.VECTORIZER_PATH):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.model = None
        self.vectorizer = None
        self._load_model()

    def _load_model(self):
        try:
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            logger.info("Model and vectorizer loaded successfully.")
        except FileNotFoundError as e:
            logger.error("Model files not found: %s", e)
            raise

    def predict(self, text: str) -> dict:
        """Return prediction label and confidence score."""
        processed = _preprocessor.preprocess(text)
        features = self.vectorizer.transform([processed])
        label = self.model.predict(features)[0]
        proba = self.model.predict_proba(features)[0]
        confidence = float(max(proba))
        return {
            "prediction": label,
            "confidence": round(confidence, 4),
            "label": "Real News" if label == "REAL" else "Fake News",
        }

    def predict_proba(self, text: str) -> dict:
        """Return class probabilities."""
        processed = _preprocessor.preprocess(text)
        features = self.vectorizer.transform([processed])
        proba = self.model.predict_proba(features)[0]
        classes = list(self.model.classes_)
        return {cls: round(float(p), 4) for cls, p in zip(classes, proba)}
