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
    # Lexical correction for obvious sentiment words the small synthetic corpus misses.
    positive_words = {'good','great','excellent','amazing','awesome','nice','love','lovely','wonderful','fantastic','perfect','best','happy','helpful','beautiful','enjoy','enjoyed','recommend','satisfied','smooth','easy','fast','brilliant','impressive','delightful'}
    negative_words = {'bad','terrible','awful','hate','hated','poor','worst','horrible','disappointing','disappointed','broken','slow','late','unhelpful','useless','angry','sad','annoying','frustrating','problem','problems','damaged','failed','failure'}
    import re, math
    tokens = re.findall(r"[a-z']+", text.lower())
    negators = {'not','no','never','hardly','isnt','wasnt','dont','didnt','cant'}
    lexical_score = 0
    negate_next = False
    for token in tokens:
        if token in negators:
            negate_next = True
            continue
        value = 1 if token in positive_words else -1 if token in negative_words else 0
        if value:
            lexical_score += -value if negate_next else value
            negate_next = False
        elif token not in {'very','really','quite','so'}:
            negate_next = False
    raw = {label: float(prob) for label, prob in zip(classes, probabilities)}
    adjusted_logits = {label: math.log(max(raw.get(label, 1e-9), 1e-9)) + (2.0 * lexical_score if label == 'positive' else -2.0 * lexical_score if label == 'negative' else 0.0) for label in classes}
    peak = max(adjusted_logits.values())
    exp_scores = {label: math.exp(value - peak) for label, value in adjusted_logits.items()}
    total = sum(exp_scores.values())
    adjusted = {label: value / total for label, value in exp_scores.items()}
    prediction = max(adjusted, key=adjusted.get)
    confidence = float(adjusted[prediction])
    explanations = {'positive':'The model and/or positive wording indicate a positive overall tone.', 'negative':'The model and/or negative wording indicate a negative overall tone.', 'neutral':'The text appears mostly factual or has little clear positive or negative wording.'}
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    summary = sentences[0] if sentences else text[:240]
    words = [w.strip(".,!?;:()[]{}\"'") for w in text.split()]
    key_points = [s[:220] for s in sentences[:3]]
    if not key_points: key_points = [text[:220]]
    tone = {"positive":"Generally positive wording", "negative":"Generally negative wording", "neutral":"Mostly factual or informational wording"}[prediction]
    return {"sentiment":prediction.capitalize(), "confidence":round(confidence,4), "sentiment_explanation":explanations[prediction], "summary":summary[:300], "emotional_tone":tone, "key_points":key_points, "method":"Hybrid TF-IDF + Logistic Regression with a small sentiment-lexicon adjustment. Confidence is an adjusted score, not a guarantee.", "class_probabilities":{c:round(float(adjusted[c]),4) for c in classes}}
