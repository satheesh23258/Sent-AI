import re
import string
from sentence_transformers import SentenceTransformer

# Initialize the global model for semantic embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

def clean_text(text):
    """
    Refined text cleaning: Strips conversational markers, removes punctuation,
    normalizes whitespace, and converts to lowercase.
    """
    if not isinstance(text, str):
        text = str(text)

    # 1. Strip conversational markers (User:, Agent:, System:)
    text = re.sub(r'(User|Agent|System):', '', text, flags=re.IGNORECASE)

    # 2. Convert to lowercase
    text = text.lower()

    # 3. Remove punctuation and special characters
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'[^a-z0-9\s]', '', text)

    # 4. Normalize whitespace
    text = " ".join(text.split())

    return text

def get_embeddings(text):
    """
    Generates semantic embeddings for the input text after cleaning.
    """
    cleaned = clean_text(text)
    embedding = model.encode(cleaned)
    return embedding