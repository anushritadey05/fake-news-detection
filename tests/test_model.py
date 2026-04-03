import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config


def test_model_file_exists():
    assert Config.MODEL_PATH.exists(), (
        f"Model file not found at {Config.MODEL_PATH}. Run `python src/train_model.py` first."
    )


def test_vectorizer_file_exists():
    assert Config.VECTORIZER_PATH.exists(), (
        f"Vectorizer file not found at {Config.VECTORIZER_PATH}. Run `python src/train_model.py` first."
    )


@pytest.fixture(scope="module")
def predictor():
    from app.utils.predictor import NewsPredictor
    return NewsPredictor()


def test_predictor_loads(predictor):
    assert predictor.model is not None
    assert predictor.vectorizer is not None


def test_predict_returns_valid_label(predictor):
    result = predictor.predict("Scientists discover new vaccine that prevents disease in clinical trials.")
    assert result["prediction"] in ("REAL", "FAKE")
    assert result["label"] in ("Real News", "Fake News")


def test_predict_confidence_range(predictor):
    result = predictor.predict("Government is secretly poisoning the water supply to control citizens!")
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_real_news_article(predictor):
    text = (
        "The Federal Reserve raised interest rates by 25 basis points on Wednesday, "
        "citing ongoing inflation pressures as the primary motivation for the decision."
    )
    result = predictor.predict(text)
    assert result["prediction"] in ("REAL", "FAKE")


def test_predict_fake_news_article(predictor):
    text = (
        "BOMBSHELL: Scientists PROVE that vaccines contain microchips designed to track "
        "every citizen! Big Pharma is hiding this from you! Share before it gets deleted!"
    )
    result = predictor.predict(text)
    assert result["prediction"] in ("REAL", "FAKE")


def test_predict_proba_sums_to_one(predictor):
    probas = predictor.predict_proba("New climate study published in Nature journal.")
    total = sum(probas.values())
    assert abs(total - 1.0) < 0.01


def test_predict_proba_has_both_classes(predictor):
    probas = predictor.predict_proba("Breaking news from the financial markets today.")
    assert "REAL" in probas
    assert "FAKE" in probas
