from pathlib import Path
import json
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from nlp_pipeline import analyze_text, ensure_nltk_data

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sentiment_model.joblib"
model = None
app = FastAPI(title="TEXTMIND NLP API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://textmind1.netlify.app"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
    max_age=600,
)

class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    padding_length: int = Field(default=16, ge=5, le=40)

class InsightsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)

@app.on_event("startup")
def startup():
    global model
    ensure_nltk_data()
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)

@app.get("/")
def root():
    return {"name":"TEXTMIND NLP API", "status":"online", "version":"2.0.0", "docs":"/docs"}

@app.get("/health")
def health():
    return {"status":"ok", "sentiment_model_loaded": model is not None}

@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    try: return analyze_text(request.text, request.padding_length)
    except (ValueError, LookupError) as exc: raise HTTPException(status_code=400, detail=str(exc))

@app.post("/insights")
def insights(request: InsightsRequest):
    if model is None: raise HTTPException(status_code=503, detail="Sentiment model is not loaded. Check backend/sentiment_model.joblib.")
    text = request.text.strip()
    if not text: raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        prediction = str(model.predict([text])[0]).strip().lower()
        probabilities = model.predict_proba([text])[0]
        classes = [str(label).strip().lower() for label in model.classes_]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sentiment model prediction failed: {type(exc).__name__}: {exc}")
    if prediction not in {"positive", "negative", "neutral"}:
        raise HTTPException(status_code=500, detail=f"Unexpected sentiment label from model: {prediction}")
    confidence = float(max(probabilities))
    explanations = {"positive":"The trained classifier found language patterns that are more associated with positive examples.", "negative":"The trained classifier found language patterns that are more associated with negative examples.", "neutral":"The trained classifier found language patterns that are more associated with factual or neutral examples."}
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    summary = sentences[0] if sentences else text[:240]
    words = [w.strip(".,!?;:()[]{}\"'") for w in text.split()]
    key_points = [s[:220] for s in sentences[:3]]
    if not key_points: key_points = [text[:220]]
    tone = {"positive":"Generally positive wording", "negative":"Generally negative wording", "neutral":"Mostly factual or informational wording"}[prediction]
    return {"sentiment":prediction.capitalize(), "confidence":round(confidence,4), "sentiment_explanation":explanations[prediction], "summary":summary[:300], "emotional_tone":tone, "key_points":key_points, "method":"TF-IDF + Logistic Regression trained on the included TEXTMIND starter corpus. Confidence is the classifier's probability estimate, not a guarantee.", "class_probabilities":{c:round(float(p),4) for c,p in zip(classes,probabilities)}}
