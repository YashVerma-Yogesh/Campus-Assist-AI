import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import joblib


STOP_WORDS = {
    "a",
    "about",
    "am",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "could",
    "do",
    "does",
    "for",
    "from",
    "give",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "list",
    "me",
    "of",
    "on",
    "please",
    "provide",
    "tell",
    "the",
    "there",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "you",
    "your",
}

SYNONYMS = {
    "accommodation": "hostel",
    "aid": "help",
    "apply": "admission",
    "assist": "help",
    "bus": "transport",
    "charges": "fee",
    "contact": "phone",
    "cost": "fee",
    "expense": "fee",
    "expenses": "fee",
    "faculties": "faculty",
    "hostels": "hostel",
    "lecturer": "faculty",
    "lecturers": "faculty",
    "mail": "email",
    "number": "phone",
    "placement": "placements",
    "professor": "faculty",
    "professors": "faculty",
    "program": "course",
    "programmes": "course",
    "programs": "course",
    "teacher": "faculty",
    "teachers": "faculty",
}

FALLBACK_RESPONSE = (
    "Sorry, I could not understand that clearly. You can ask about courses, fees, "
    "admissions, hostel, faculty, placements, transport, exams, or contact details."
)


@dataclass(frozen=True)
class ChatbotResult:
    response: str
    tag: str
    confidence: float


def normalize_token(token):
    token = SYNONYMS.get(token, token)

    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 4 and token.endswith("es"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]

    return SYNONYMS.get(token, token)


def preprocess(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    clean_tokens = []

    for token in tokens:
        token = normalize_token(token)
        if token and token not in STOP_WORDS:
            clean_tokens.append(token)

    return " ".join(clean_tokens)


def load_intents(intents_path):
    with Path(intents_path).open("r", encoding="utf-8") as file:
        data = json.load(file)

    return data["intents"]


class CollegeChatbot:
    def __init__(self, model_path, vectorizer_path, intents_path, threshold=0.12):
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.intents = load_intents(intents_path)
        self.responses = {
            intent["tag"]: intent["responses"] for intent in self.intents
        }
        self.threshold = threshold

    def reply(self, user_input):
        clean_text = preprocess(user_input)
        if not clean_text:
            return ChatbotResult(FALLBACK_RESPONSE, "fallback", 0.0)

        features = self.vectorizer.transform([clean_text])

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(features)[0]
            best_index = probabilities.argmax()
            confidence = float(probabilities[best_index])
            predicted_tag = self.model.classes_[best_index]
        else:
            predicted_tag = self.model.predict(features)[0]
            confidence = 1.0

        if confidence < self.threshold:
            return ChatbotResult(FALLBACK_RESPONSE, "fallback", confidence)

        responses = self.responses.get(predicted_tag)
        if not responses:
            return ChatbotResult(FALLBACK_RESPONSE, "fallback", confidence)

        return ChatbotResult(random.choice(responses), predicted_tag, confidence)
