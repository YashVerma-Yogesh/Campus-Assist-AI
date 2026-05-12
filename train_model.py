from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from chatbot_engine import load_intents, preprocess


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INTENTS_PATH = BASE_DIR / "intents.json"
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "model.pkl"
DEFAULT_VECTORIZER_PATH = BASE_DIR / "model" / "vectorizer.pkl"


def build_training_data(intents):
    texts = []
    labels = []

    for intent in intents:
        tag = intent["tag"]
        for pattern in intent["patterns"]:
            clean_pattern = preprocess(pattern)
            if clean_pattern:
                texts.append(clean_pattern)
                labels.append(tag)

    if not texts:
        raise ValueError("No training patterns were found in intents.json")

    return texts, labels


def train_and_save(
    intents_path=DEFAULT_INTENTS_PATH,
    model_path=DEFAULT_MODEL_PATH,
    vectorizer_path=DEFAULT_VECTORIZER_PATH,
):
    intents = load_intents(intents_path)
    texts, labels = build_training_data(intents)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b",
    )
    features = vectorizer.fit_transform(texts)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(features, labels)

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    return {
        "patterns": len(texts),
        "intents": len(set(labels)),
        "model_path": str(model_path),
        "vectorizer_path": str(vectorizer_path),
    }


if __name__ == "__main__":
    summary = train_and_save()
    print(
        "Trained chatbot model with "
        f"{summary['patterns']} patterns across {summary['intents']} intents."
    )
    print(f"Saved model to {summary['model_path']}")
    print(f"Saved vectorizer to {summary['vectorizer_path']}")
