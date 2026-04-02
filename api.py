from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uuid
import csv
import os
import joblib
import re
import redis
import json
import threading
import time
from datetime import datetime
from functools import lru_cache
from core.detection_engine import predict_sms_phishing, predict_url_phishing
from core.cognitive_layer import CognitiveVulnerability
from core.adversarial import is_adversarial, predict_robust
from core.fusion import fuse
from core.preprocessing import preprocess_for_detection
from core.context_engine import get_context_score
from core.explanation_formatter import format_explanation
from core.score_calculator import calculate_technical_score, calculate_explanation_confidence, calculate_trust_score
from core.user_reputation import update_user_reputation, get_user_reputation
from core.online_model import OnlineLearner
from core.input_drift import DriftDetector

app = FastAPI(title="PhishShield Detection API", version="1.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

cognitive = CognitiveVulnerability()

# Load adaptive model (if available)
adaptive_model = None
adaptive_vectorizer = None
try:
    adaptive_model = joblib.load('models/adaptive_sgd.pkl')
    adaptive_vectorizer = joblib.load('models/adaptive_vectorizer.pkl')
    print("Adaptive model loaded successfully.")
except:
    print("Adaptive model not found – will not adjust uncertain predictions.")

# Redis connection
try:
    redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True, socket_connect_timeout=2)
    redis_client.ping()
    print("Connected to Redis")
    USE_REDIS = True
except Exception as e:
    print(f"Redis connection failed: {e}. Using in-memory cache.")
    USE_REDIS = False
    detection_cache = {}

@lru_cache(maxsize=1000)
def cached_preprocess(content: str, input_type: str) -> str:
    return preprocess_for_detection(content, input_type)

# Online Learner
online_learner = OnlineLearner()
print("Online learner initialized.")

# Drift Detector (optional, may not be ready)
drift_detector = DriftDetector()

_text_vectorizer = None
def get_text_vectorizer():
    global _text_vectorizer
    if _text_vectorizer is None:
        try:
            _text_vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        except:
            pass
    return _text_vectorizer

class DetectionRequest(BaseModel):
    type: str
    content: str

class FeedbackRequest(BaseModel):
    request_id: str
    feedback_label: str
    content: str
    type: str
    user_id: str = "anonymous"

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/metrics")
async def get_metrics():
    """Return system health metrics (accuracy, feedback count, blacklist size)."""
    try:
        with open('metrics.json', 'r') as f:
            metrics = json.load(f)
        return metrics
    except:
        # Fallback placeholder
        return {
            "text_model_accuracy": 0.0,
            "url_model_accuracy": 0.0,
            "feedback_count": 0,
            "blacklist_size": 0,
            "last_update": datetime.now().isoformat()
        }

@app.post("/detect")
async def detect(request: DetectionRequest):
    cleaned_content = cached_preprocess(request.content, request.type)

    # Adversarial detection (early)
    adv_flag = False
    if request.type in ['sms', 'email']:
        adv_flag = is_adversarial(cleaned_content)

    # Detection
    if request.type in ['sms', 'email']:
        if adv_flag:
            robust_score = predict_robust(cleaned_content)
            if robust_score is not None:
                model_score = robust_score
                print("DEBUG: Used robust model for adversarial input")
            else:
                model_score = predict_sms_phishing(cleaned_content)
        else:
            model_score = predict_sms_phishing(cleaned_content)

        if 0.4 < model_score < 0.6:
            context_score = get_context_score(cleaned_content)
            model_score = model_score * 0.6 + context_score * 0.4
    elif request.type == 'url':
        model_score = predict_url_phishing(cleaned_content)
    else:
        raise HTTPException(400, "Invalid type")

    # Cognitive vulnerability
    cognitive_score, cognitive_reasons = cognitive.score(cleaned_content)

    # Fusion
    final_score, risk_level, confidence, fusion_reasons = fuse(model_score, cognitive_score, adv_flag, request.type)

    all_reasons = cognitive_reasons + fusion_reasons
    if adv_flag and "adversarial" not in str(all_reasons).lower():
        all_reasons.append("Input appears manipulated")

    # Online learning for uncertain cases
    if 0.4 < final_score < 0.6:
        online_score = online_learner.predict_proba(cleaned_content)
        final_score = final_score * 0.6 + online_score * 0.4
        all_reasons.append("⚙️ Online model used to refine prediction")

    # Drift detection (text only)
    if request.type in ['sms', 'email']:
        vectorizer = get_text_vectorizer()
        if vectorizer is not None:
            try:
                vec = vectorizer.transform([cleaned_content]).toarray()[0]
                if drift_detector.is_drift(vec):
                    all_reasons.append("⚠️ Input differs significantly from training data – proceed with caution")
            except:
                pass

    # Adaptive learning integration
    adaptive_adjusted = False
    if adaptive_model is not None and 0.4 < final_score < 0.6:
        try:
            vec = adaptive_vectorizer.transform([cleaned_content])
            adaptive_prob = adaptive_model.predict_proba(vec)[0][1]
            final_score = final_score * 0.6 + adaptive_prob * 0.4
            adaptive_adjusted = True
            all_reasons.append("⚙️ Adaptive model used to refine prediction")
        except Exception as e:
            print(f"Adaptive model error: {e}")

    # Safe domain whitelist
    whitelisted = False
    if request.type == 'url':
        safe_domains = [
            'example.com', 'github.com', 'google.com', 'microsoft.com', 'amazon.com',
            'wikipedia.org', 'stackoverflow.com', 'apple.com', 'yahoo.com', 'bing.com',
            'localhost', '127.0.0.1'
        ]
        url_lower = request.content.lower()
        if any(domain in url_lower for domain in safe_domains):
            risk_level = "LOW"
            confidence = 0.05
            final_score = 0.05
            all_reasons.append("✅ Domain is in safe whitelist")
            whitelisted = True

    # Rule-based overrides (if not whitelisted)
    if not whitelisted and request.type in ['sms', 'email']:
        content_lower = request.content.lower()
        if ('bank' in content_lower and 'suspended' in content_lower) or \
           ('account' in content_lower and 'suspended' in content_lower) or \
           ('urgent' in content_lower and 'click' in content_lower) or \
           ('verify' in content_lower and 'immediately' in content_lower) or \
           ('paypal' in content_lower and 'limited' in content_lower) or \
           ('sbi' in content_lower and 'blocked' in content_lower) or \
           ('kyc' in content_lower and 'update' in content_lower):
            risk_level = "HIGH"
            confidence = max(confidence, 0.92)
            final_score = max(final_score, 0.92)
            if "rule-based override" not in str(all_reasons).lower():
                all_reasons.append("⚠️ Phishing pattern detected (rule-based safety net)")

    # URL override (suspicious domains) – skip if whitelisted
    if not whitelisted and request.type == 'url':
        url_lower = request.content.lower()
        suspicious_domains = [
            'paypa1.com', 'faceb00k.com', 'amaz0n.com', 'go0gle.com', 'micr0soft.com',
            'netflx.com', 'paypai.com', 'sbi-secure-verify.com', 'indypost-delivery.in'
        ]
        if any(domain in url_lower for domain in suspicious_domains):
            risk_level = "HIGH"
            confidence = max(confidence, 0.95)
            final_score = max(final_score, 0.95)
            all_reasons.append("⚠️ Known phishing domain pattern detected (homoglyph attack)")
        elif any(shortener in url_lower for shortener in ['bit.ly', 'tinyurl', 'goo.gl', 't.co']):
            risk_level = "HIGH"
            confidence = max(confidence, 0.85)
            final_score = max(final_score, 0.85)
            all_reasons.append("⚠️ Suspicious URL shortener – destination hidden")

    # Final risk level based on final_score (if not already set)
    if not whitelisted and risk_level not in ["HIGH", "LOW"]:
        if final_score >= 0.55:
            risk_level = "HIGH"
        elif final_score >= 0.35:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

    decision = "phishing" if risk_level != "LOW" else "legitimate"

    # Cache for feedback
    request_id = str(uuid.uuid4())
    cache_ttl = 300
    if USE_REDIS:
        redis_client.setex(f"detect:{request_id}", cache_ttl, final_score)
        redis_client.setex(f"decision:{request_id}", cache_ttl, decision)
    else:
        detection_cache[request_id] = final_score

    # User-friendly explanation
    user_explanation = format_explanation(risk_level, cognitive_reasons, fusion_reasons, request.type)

    # Additional scores
    technical_score = calculate_technical_score(model_score, cognitive_score, request.type)
    explanation_confidence = calculate_explanation_confidence(cognitive_reasons, fusion_reasons)
    trust_score = calculate_trust_score(request_id)
    decision_confidence = final_score

    # Convert numpy types to Python native
    adv_flag = bool(adv_flag)
    model_score = float(model_score)
    cognitive_score = float(cognitive_score)
    final_score = float(final_score)
    confidence = float(confidence)
    technical_score = float(technical_score)
    explanation_confidence = float(explanation_confidence)
    trust_score = float(trust_score)
    decision_confidence = float(decision_confidence)

    return {
        "request_id": request_id,
        "decision": decision,
        "risk_level": risk_level,
        "confidence": decision_confidence,
        "model_score": model_score,
        "cognitive_score": cognitive_score,
        "final_score": final_score,
        "adversarial_detected": adv_flag,
        "explanation": all_reasons[:5],
        "user_explanation": user_explanation,
        "technical_score": technical_score,
        "explanation_confidence": explanation_confidence,
        "trust_score": trust_score,
        "decision_confidence": decision_confidence,
        "adaptive_adjusted": adaptive_adjusted
    }

@app.post("/feedback")
async def feedback(request: FeedbackRequest):
    # Retrieve final_score and decision from cache
    if USE_REDIS:
        score_str = redis_client.get(f"detect:{request.request_id}")
        final_score = float(score_str) if score_str is not None else 0.5
        decision_str = redis_client.get(f"decision:{request.request_id}")
        redis_client.delete(f"detect:{request.request_id}")
        redis_client.delete(f"decision:{request.request_id}")
    else:
        final_score = detection_cache.pop(request.request_id, 0.5)
        decision_str = None

    # Compute trust score based on model confidence and user label
    trust_score = 0.5
    if final_score > 0.8 and request.feedback_label == 'safe':
        trust_score = 0.2
    elif final_score < 0.2 and request.feedback_label == 'phishing':
        trust_score = 0.2
    elif final_score > 0.8 and request.feedback_label == 'phishing':
        trust_score = 0.9
    elif final_score < 0.2 and request.feedback_label == 'safe':
        trust_score = 0.9
    else:
        trust_score = 0.8 - (0.3 * abs(final_score - 0.5) * 2)
        trust_score = max(0.2, min(0.9, trust_score))

    # Validate content
    content = request.content.strip()
    if len(content) < 5:
        trust_score = 0.0
    elif re.search(r'(.)\1{10,}', content):
        trust_score = 0.0
    elif content.isupper():
        trust_score *= 0.8

    # Update user reputation (if decision was known)
    was_correct = False
    if decision_str:
        was_correct = (decision_str == 'phishing' and request.feedback_label == 'phishing') or \
                      (decision_str == 'legitimate' and request.feedback_label == 'safe')
    update_user_reputation(request.user_id, was_correct, final_score)

    # Update online learner with this feedback
    label = 1 if request.feedback_label == 'phishing' else 0
    online_learner.update([request.content], [label])

    # Save feedback
    record = {
        "timestamp": datetime.now().isoformat(),
        "request_id": request.request_id,
        "feedback_label": request.feedback_label,
        "content": content,
        "type": request.type,
        "trust_score": trust_score,
        "user_id": request.user_id
    }
    csv_file = "feedback_log.csv"
    file_exists = os.path.isfile(csv_file)
    fieldnames = ["timestamp", "request_id", "feedback_label", "content", "type", "trust_score", "user_id"]
    with open(csv_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)

    print(f"Feedback saved: {record}")
    return {"status": "feedback received", "request_id": request.request_id}