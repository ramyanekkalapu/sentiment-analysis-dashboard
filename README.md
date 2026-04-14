# Sentiment Analysis Dashboard

A portfolio-ready full-stack project that classifies text as **Positive** or **Negative** using a small PyTorch model served through a Flask API, with a React frontend for live predictions.

## Tech Stack
- **Backend:** Python, Flask, PyTorch, scikit-learn
- **Frontend:** React + Vite
- **ML:** TF-IDF + simple neural network classifier

## Features
- Train a sentiment model locally
- Serve predictions via REST API
- React dashboard for entering text and viewing prediction/confidence
- Clean repo structure for GitHub portfolio use

## Folder Structure
```text
sentiment-analysis-dashboard/
  backend/
    app.py
    train.py
    requirements.txt
  frontend/
    package.json
    vite.config.js
    index.html
    src/
      App.jsx
      main.jsx
      styles.css
  .gitignore
  README.md
```

## How to Run

### 1. Backend setup
```bash
cd backend
python -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate    # Windows
pip install -r requirements.txt
python train.py
python app.py
```

The API runs on `http://localhost:5000`.

### 2. Frontend setup
Open a second terminal:
```bash
cd frontend
npm install
npm run dev
```

The frontend runs on `http://localhost:5173`.

## API
### POST `/predict`
Request:
```json
{
  "text": "I really enjoyed using this product"
}
```

Response:
```json
{
  "label": "Positive",
  "confidence": 0.91,
  "probabilities": {
    "negative": 0.09,
    "positive": 0.91
  }
}
```

## Notes
- This is a **portfolio-safe recreation** inspired by the sentiment analysis project on your resume.
- It is intentionally simple and easy to explain in interviews.
- You can improve it later by using a larger dataset, model persistence, charts, user history, or deployment.

## Good future improvements
- Add charts for prediction trends
- Save prediction history to a database
- Deploy backend to Render/Azure and frontend to Vercel
- Replace TF-IDF with transformer embeddings
