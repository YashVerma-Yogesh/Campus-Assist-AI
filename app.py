import os
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from chatbot_engine import CollegeChatbot


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "model" / "vectorizer.pkl"
INTENTS_PATH = BASE_DIR / "intents.json"


def ensure_model_files():
    if MODEL_PATH.exists() and VECTORIZER_PATH.exists():
        return

    from train_model import train_and_save

    train_and_save(
        intents_path=INTENTS_PATH,
        model_path=MODEL_PATH,
        vectorizer_path=VECTORIZER_PATH,
    )


def create_app():
    ensure_model_files()
    bot = CollegeChatbot(
        model_path=MODEL_PATH,
        vectorizer_path=VECTORIZER_PATH,
        intents_path=INTENTS_PATH,
    )

    app = Flask(__name__)

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.post("/api/chat")
    @app.post("/chat")
    def chat():
        payload = request.get_json(silent=True) or {}
        user_message = str(payload.get("message", "")).strip()
        result = bot.reply(user_message)
        return jsonify(
            {
                "response": result.response,
                "tag": result.tag,
                "confidence": round(result.confidence, 3),
                "timestamp": datetime.now().strftime("%I:%M %p"),
            }
        )

    @app.post("/get")
    def legacy_chat():
        user_message = request.form.get("msg", "").strip()
        result = bot.reply(user_message)
        return jsonify({"response": result.response})

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5051"))
    app.run(host="127.0.0.1", port=port, debug=True, use_reloader=False)
