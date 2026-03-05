import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils.preprocess import get_embeddings

# Mock Knowledge Base for recommendation demonstration
KB_ARTICLES = {
    "How to reset password": "To reset your password, click on 'Forgot Password' at the login screen.",
    "Payment Methods": "We accept Credit Cards, PayPal, and Bank Transfers.",
    "Refund Policy": "Refunds are processed within 5-7 business days for eligible requests.",
    "System Requirements": "The dashboard works best on Chrome, Firefox, and Safari on Windows/macOS."
}

# Pre-compute KB embeddings (for demo purposes)
KB_TITLES = list(KB_ARTICLES.keys())
KB_EMBEDDINGS = np.array([get_embeddings(title) for title in KB_TITLES])

def find_duplicates(ticket_embedding, existing_embeddings, threshold=0.8):
    if not existing_embeddings:
        return []
    
    # Calculate similarities
    similarities = cosine_similarity([ticket_embedding], existing_embeddings)[0]
    
    # Filter by threshold
    duplicates = [
        {"index": i, "score": float(score)}
        for i, score in enumerate(similarities) if score >= threshold
    ]
    
    return sorted(duplicates, key=lambda x: x['score'], reverse=True)

def recommend_kb_articles(ticket_embedding, top_n=2):
    # Calculate similarity with KB articles
    similarities = cosine_similarity([ticket_embedding], KB_EMBEDDINGS)[0]
    
    # Get top N matches
    top_indices = np.argsort(similarities)[-top_n:][::-1]
    
    recommendations = []
    for idx in top_indices:
        recommendations.append({
            "title": KB_TITLES[idx],
            "content": KB_ARTICLES[KB_TITLES[idx]],
            "score": float(similarities[idx])
        })
    
    return recommendations