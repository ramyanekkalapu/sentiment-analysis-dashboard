from __future__ import annotations

import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


SAMPLES = [
    ("I love this product. It works great and feels premium.", 1),
    ("Amazing quality and fast delivery. Very happy.", 1),
    ("The experience was excellent and I would buy again.", 1),
    ("This app is intuitive, useful, and reliable.", 1),
    ("Absolutely fantastic support and smooth performance.", 1),
    ("I am impressed by how easy and enjoyable it is.", 1),
    ("Worst purchase ever. Completely disappointed.", 0),
    ("The product is bad and stopped working quickly.", 0),
    ("Terrible experience. I want a refund.", 0),
    ("Very frustrating and poor quality overall.", 0),
    ("The app crashes often and feels broken.", 0),
    ("Not worth the money. I regret buying it.", 0),
]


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


def main() -> None:
    texts = [text for text, _ in SAMPLES]
    labels = [label for _, label in SAMPLES]

    vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 2))
    x = vectorizer.fit_transform(texts).toarray()
    y = torch.tensor(labels, dtype=torch.long)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)

    model = SentimentModel(input_dim=x_train_tensor.shape[1])
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    epochs = 150
    for _ in range(epochs):
        optimizer.zero_grad()
        outputs = model(x_train_tensor)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        logits = model(x_test_tensor)
        predictions = torch.argmax(logits, dim=1)
        accuracy = accuracy_score(y_test.numpy(), predictions.numpy())

    torch.save(model.state_dict(), "sentiment_model.pt")
    joblib.dump(vectorizer, "vectorizer.pkl")

    print(f"Training complete. Test accuracy: {accuracy:.2f}")
    print("Saved model to sentiment_model.pt and vectorizer to vectorizer.pkl")


if __name__ == "__main__":
    main()
