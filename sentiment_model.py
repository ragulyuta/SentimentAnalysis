import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------------
# Load Dataset
# -----------------------------------
df = pd.read_csv("train_data.csv")
print(df.columns)
print(df.head())

text_col = "sentence"
target_col = "sentiment"

# -----------------------------------
# Text Cleaning Function
# -----------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Clean text
df["clean_text"] = df[text_col].astype(str).apply(clean_text)

print("\n🧹 Cleaned text samples:")
print(df[["clean_text", target_col]].head())

# -----------------------------------
# TF-IDF Vectorization
# -----------------------------------
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df["clean_text"])
y = df[target_col]

print("\n📈 TF-IDF Matrix Shape:", X.shape)

# -----------------------------------
# Train / Test Split
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n📊 Training data shape:", X_train.shape)
print("📊 Testing data shape:", X_test.shape)

# -----------------------------------
# Model Training
# -----------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("\n✅ Model training complete.")

# -----------------------------------
# Model Evaluation
# -----------------------------------
y_pred = model.predict(X_test)

print("\n📋 Model Evaluation Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------------
# Testing a Single Example
# -----------------------------------
new_text = "i am happy today"
cleaned_text = clean_text(new_text)
new_tfidf = tfidf.transform([cleaned_text])
pred = model.predict(new_tfidf)[0]

sentiment = "Positive 😊" if pred in [1, 4] else "Negative 😞"

print(f"\n💬 Text: {new_text}")
print(f"Predicted Sentiment: {sentiment}")
# Save model and TF-IDF for web app
import joblib
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")
