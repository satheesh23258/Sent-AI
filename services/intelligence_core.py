import joblib
import os
import sys
import numpy as np

# Add project root to sys.path
sys.path.append(os.getcwd())

from utils.preprocess import clean_text, get_embeddings
from services.nlp_engine import get_nlp_analysis

# 1. Load Advanced Models and Vectorizer
models_path = 'ai-support-system/models/'
vectorizer = joblib.load(os.path.join(models_path, 'advanced_vectorizer.pkl'))
sla_model = joblib.load(os.path.join(models_path, 'sla_model.pkl'))
priority_model = joblib.load(os.path.join(models_path, 'priority_model.pkl'))
complexity_model = joblib.load(os.path.join(models_path, 'complexity_model.pkl'))
cluster_model = joblib.load(os.path.join(models_path, 'root_cause_clusters.pkl'))

def analyze_ticket(ticket_text):
    # a. Clean the input text
    cleaned_text = clean_text(ticket_text)
    
    # b. Transform into TF-IDF vector
    tfidf_vec = vectorizer.transform([cleaned_text])
    
    # c. Generate NLP insights
    nlp_insights = get_nlp_analysis(ticket_text)
    
    # d. Use models to predict scores/categories
    sla_risk = sla_model.predict(tfidf_vec)[0]
    priority = priority_model.predict(tfidf_vec)[0]
    complexity = round(float(complexity_model.predict(tfidf_vec)[0]), 2)
    
    # e. Determine Cluster ID
    cluster_id = int(cluster_model.predict(tfidf_vec)[0])
    
    # f. Rule-based suggested replies
    intent = nlp_insights.get('intent', {}).get('label', 'general')
    replies = {
        'refund': "We have received your refund request. Our billing team will review it within 3-5 business days.",
        'tech support': "It sounds like you're having technical trouble. Please try clearing your cache or check our status page.",
        'billing': "For billing inquiries, please ensure your payment method is up to date in the account settings.",
        'account access': "If you are locked out, please use the 'Forgot Password' link to trigger a secure reset.",
        'feedback': "Thank you for your feedback! We've shared this with our product team for review."
    }
    suggested_reply = replies.get(intent, "Thank you for contacting support. An agent will be with you shortly.")

    # Structure final JSON report
    report = {
        'ticket_analysis': {
            'cleaned_content': cleaned_text,
            'priority': str(priority),
            'sla_breach_risk': str(sla_risk),
            'complexity_score': complexity,
            'root_cause_cluster': cluster_id
        },
        'nlp_insights': nlp_insights,
        'automation': {
            'suggested_reply': suggested_reply
        }
    }
    
    return report