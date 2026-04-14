from __future__ import annotations

import os

import joblib
import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from flask_cors import CORS


class SentimentModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32, num_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "sentiment_model.pt")

if not os.path.exists(VECTORIZER_PATH) or not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model files not found. Run `python train.py` inside the backend folder first."
    )

vectorizer = joblib.load(VECTORIZER_PATH)
input_dim = len(vectorizer.get_feature_names_out())

model = SentimentModel(input_dim=input_dim)
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
model.eval()

app = Flask(__name__)
CORS(app)


@app.get("/health")
def health() -> tuple[dict[str, str], int]:
    return {"status": "ok"}, 200


@app.post("/predict")
def predict() -> tuple[dict, int]:
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()

    if not text:
        return {"error": "Text is required."}, 400

    features = vectorizer.transform([text]).toarray()
    tensor = torch.tensor(features, dtype=torch.float32)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].tolist()
        prediction = int(torch.argmax(logits, dim=1)[0].item())

    label = "Positive" if prediction == 1 else "Negative"
    response = {
        "label": label,
        "confidence": round(max(probabilities), 4),
        "probabilities": {
            "negative": round(probabilities[0], 4),
            "positive": round(probabilities[1], 4),
        },
    }
    return jsonify(response), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
