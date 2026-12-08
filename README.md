# TEXTMIND — NLP Preprocessing + Trained Sentiment Analysis

## What's included
- Existing NLTK preprocessing API (`POST /analyze`).
- Trained 3-class sentiment classifier (`POST /insights`) using TF-IDF + Logistic Regression.
- Model artifact: `backend/sentiment_model.joblib`.
- Reproducible training script: `backend/train_sentiment.py`.
- Starter labelled corpus: `training_data/sentiment_training_data.csv`.
- Static frontend configured for `https://textmind-api.onrender.com`.

## Important training-data disclosure
The included starter model was trained on a locally curated, template-generated corpus with positive, negative, and neutral labels. It is a real fitted scikit-learn model, but this corpus is not a representative benchmark dataset and may produce optimistic held-out scores due to repeated templates. Do not present its accuracy as real-world performance. For a stronger project, replace the CSV with a real labelled dataset (columns `text,label`) and retrain.

## Deploy backend to Render
1. Push the contents of this project to your GitHub repository.
2. In Render, create/update a Web Service for that repository. Set Root Directory to `backend`.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Keep Python 3.12.11. The model file is included in `backend/`.
6. Check `/health` and `/docs`. `/health` should show `sentiment_model_loaded: true`.

## Deploy frontend to Netlify
1. Extract the ZIP. Open its `frontend` folder.
2. Drag the three files inside `frontend` (`index.html`, `styles.css`, `app.js`) into Netlify Drop / your site's manual deploy area.
3. The frontend is configured to call `https://textmind-api.onrender.com`.

## Retrain locally (Windows)
From the project root:
```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r backend\requirements.txt
py backend\train_sentiment.py
```
To use a real dataset, prepare a CSV with `text,label` columns and run:
```powershell
py backend\train_sentiment.py path\to\your_dataset.csv
```
Then redeploy the updated `backend/sentiment_model.joblib` and `backend/training_metrics.json`.

## API examples
`POST /insights` JSON: `{"text":"The product is excellent and easy to use."}`
Returns sentiment, class probabilities, confidence estimate, explanation, summary, and key points.
