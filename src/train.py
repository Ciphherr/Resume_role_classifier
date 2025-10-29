# src/train.py

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

# --- Local Imports ---
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))  # add project root
from src.preprocessing import clean_text

# --- Paths ---
DATA_PATH = os.path.join('data', 'resume_dataset.csv')
MODEL_PATH = os.path.join('models', 'resume_classifier.joblib')

# --- Ensure models folder exists ---
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

# --- Load dataset ---
print("📂 Loading dataset...")
df = pd.read_csv(DATA_PATH, encoding='latin-1')
print(f"Dataset shape: {df.shape}")

# --- Preprocess resumes ---
print("🧹 Cleaning text data...")
df['cleaned_resume'] = df['Resume'].apply(clean_text)

# --- Split dataset ---
X = df['cleaned_resume']
y = df['Category']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Create Pipeline ---
print("⚙️  Training model...")
model = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000)),
    ('clf', LogisticRegression(max_iter=1000))
])

# --- Train ---
model.fit(X_train, y_train)

# --- Evaluate ---
print("✅ Evaluating model...")
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --- Save Model ---
print(f"💾 Saving model to {MODEL_PATH}...")
joblib.dump(model, MODEL_PATH)
print("Training complete!")
