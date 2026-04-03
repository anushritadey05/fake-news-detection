import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    BASE_DIR = BASE_DIR
    DATA_DIR = BASE_DIR / "data"
    MODELS_DIR = BASE_DIR / "models"
    PROCESSED_DIR = BASE_DIR / "data" / "processed"

    DATASET_PATH = DATA_DIR / "news_dataset.csv"
    MODEL_PATH = MODELS_DIR / "fake_news_classifier.pkl"
    VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"

    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    MAX_FEATURES = 5000
    NGRAM_RANGE = (1, 2)

    FLASK_SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
    DEBUG = os.environ.get("FLASK_DEBUG", "False").lower() == "true"
    PORT = int(os.environ.get("PORT", 5000))

    LOG_LEVEL = "INFO"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
