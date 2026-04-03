import logging
from flask import Blueprint, render_template, request, jsonify
from app.utils.predictor import NewsPredictor

logger = logging.getLogger(__name__)
main_bp = Blueprint("main", __name__)

_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = NewsPredictor()
    return _predictor


@main_bp.route("/")
def index():
    return render_template("index.html")


@main_bp.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        text = data.get("text", "").strip()

        if not text:
            return jsonify({"error": "No text provided. Please enter a news article."}), 400

        if len(text) < 20:
            return jsonify({"error": "Text is too short. Please enter a longer news article."}), 400

        if len(text) > 50000:
            return jsonify({"error": "Text is too long. Please limit to 50,000 characters."}), 400

        predictor = get_predictor()
        result = predictor.predict(text)
        probas = predictor.predict_proba(text)

        return jsonify({
            "prediction": result["prediction"],
            "label": result["label"],
            "confidence": result["confidence"],
            "probabilities": probas,
        })

    except FileNotFoundError:
        logger.error("Model files not found")
        return jsonify({"error": "Model not loaded. Please train the model first."}), 503

    except Exception:
        logger.exception("Prediction error")
        return jsonify({"error": "An internal error occurred. Please try again."}), 500
