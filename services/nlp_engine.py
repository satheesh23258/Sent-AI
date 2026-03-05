from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Detect device
device = 0 if torch.cuda.is_available() else -1

try:
    # 1. High-speed Summarization (DistilBART)
    summ_name = 'sshleifer/distilbart-cnn-12-6'
    summ_tokenizer = AutoTokenizer.from_pretrained(summ_name)
    summ_model = AutoModelForSeq2SeqLM.from_pretrained(summ_name).to('cuda' if device == 0 else 'cpu')

    # 2. Fast Intent Detection (DistilBERT-based Zero-Shot)
    intent_classifier = pipeline('zero-shot-classification', model='typeform/distilbert-base-uncased-mnli', device=device)

    # 3. Efficient Emotion Analysis (DistilBERT)
    emotion_classifier = pipeline('text-classification', model='bhadresh-savani/distilbert-base-uncased-emotion', device=device)
    
    logger.info(f"NLP Engine initialized on {'GPU' if device == 0 else 'CPU'}")
except Exception as e:
    logger.error(f"Initialization error: {e}")

def get_nlp_analysis(text):
    if not text or not isinstance(text, str):
        return {'error': 'Invalid input'}

    results = {}
    try:
        # Summarization
        inputs = summ_tokenizer([text], max_length=1024, return_tensors='pt', truncation=True).to(summ_model.device)
        summary_ids = summ_model.generate(inputs['input_ids'], num_beams=2, max_length=50, min_length=10)
        results['summary'] = summ_tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        # Intent Detection
        candidate_labels = ['refund', 'tech support', 'billing', 'account access', 'feedback']
        intent = intent_classifier(text, candidate_labels=candidate_labels)
        results['intent'] = {'label': intent['labels'][0], 'score': float(intent['scores'][0])}

        # Emotion Detection
        emo = emotion_classifier(text)[0]
        results['emotion'] = {'label': emo['label'], 'score': float(emo['score'])}

    except Exception as e:
        logger.error(f"Inference error: {e}")
        results['error'] = str(e)

    return results