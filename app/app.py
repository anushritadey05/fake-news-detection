import logging
from flask import Flask
from src.config import Config


def create_app():
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.secret_key = Config.FLASK_SECRET_KEY

    logging.basicConfig(level=Config.LOG_LEVEL, format=Config.LOG_FORMAT)

    from app.routes import main_bp
    app.register_blueprint(main_bp)

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(debug=Config.DEBUG, port=Config.PORT)
