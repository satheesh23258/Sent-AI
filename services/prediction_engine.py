
import joblib
import sys
# Ensure ai-support-system is in sys.path for relative imports to work correctly
if "ai-support-system" not in sys.path:
    sys.path.append("ai-support-system")
from utils.preprocess import clean_text # Relative import for clean_text

vectorizer = joblib.load("ai-support-system/models/vectorizer.pkl")
category_model = joblib.load("ai-support-system/models/category_model.pkl")
priority_model = joblib.load("ai-support-system/models/priority_model.pkl")
esc_model = joblib.load("ai-support-system/models/escalation_model.pkl")

def predict_category(text):
    clean = clean_text(text)
    vec = vectorizer.transform([clean])
    result = category_model.predict(vec)
    return result[0]

def predict_priority(text):
    clean = clean_text(text)
    vec = vectorizer.transform([clean])
    result = priority_model.predict(vec)
    return result[0]

def predict_escalation(text):
    clean = clean_text(text)
    vec = vectorizer.transform([clean])
    result = esc_model.predict(vec)
    return result[0]
