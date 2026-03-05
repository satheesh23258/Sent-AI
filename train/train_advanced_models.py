import pandas as pd
import joblib
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from utils.preprocess import clean_text

# 1. Load Data
data_path = 'ai-support-system/data/tickets.csv'
if not os.path.exists(data_path):
    raise FileNotFoundError(f'Dataset not found at {data_path}')

df = pd.read_csv(data_path)

# 2. Preprocessing
df['clean_issue'] = df['issue_description'].apply(clean_text)
X = df['clean_issue']

# 3. Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X_vec = vectorizer.fit_transform(X)

# 4. Train Models
# SLA Breach Prediction (Classification)
sla_model = LogisticRegression(max_iter=1000)
sla_model.fit(X_vec, df['sla_breached'])

# Priority Prediction (Classification)
priority_model = RandomForestClassifier(n_estimators=50)
priority_model.fit(X_vec, df['priority'])

# Complexity Score (Regression)
complexity_model = RandomForestRegressor(n_estimators=50)
complexity_model.fit(X_vec, df['issue_complexity_score'])

# Root Cause Analysis (Clustering) - Corrected n_init
kmeans_model = KMeans(n_clusters=5, n_init='auto', random_state=42)
kmeans_model.fit(X_vec)

# 5. Save Models
models_dir = 'ai-support-system/models/'
os.makedirs(models_dir, exist_ok=True)

joblib.dump(vectorizer, os.path.join(models_dir, 'advanced_vectorizer.pkl'))
joblib.dump(sla_model, os.path.join(models_dir, 'sla_model.pkl'))
joblib.dump(priority_model, os.path.join(models_dir, 'priority_model.pkl'))
joblib.dump(complexity_model, os.path.join(models_dir, 'complexity_model.pkl'))
joblib.dump(kmeans_model, os.path.join(models_dir, 'root_cause_clusters.pkl'))

print('All advanced models trained and saved successfully.')