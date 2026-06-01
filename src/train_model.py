import pandas as pd
import re
import nltk
import joblib
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Download NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

# Load data
print("Loading data...")
fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

# Add labels: 0 = Fake, 1 = Real
fake["label"] = 0
true["label"] = 1

# Combine datasets
df = pd.concat([fake, true], axis=0)
df = df.sample(frac=1).reset_index(drop=True)

print(f"Total articles: {len(df)}")
print(f"Fake articles: {len(fake)}")
print(f"Real articles: {len(true)}")

# Text cleaning function
stop_words = set(stopwords.words("english"))

def clean_text(text):
    """Clean and preprocess text"""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

print("\nCleaning text...")
df["clean_text"] = df["text"].apply(clean_text)

# TF-IDF Vectorization
print("Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["clean_text"])
y = df["label"]

# Train-test split
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Logistic Regression model
print("Training Logistic Regression model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate model
print("\nEvaluating model...")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fake (0)", "Real (1)"]))

# Save model and vectorizer
print("\nSaving model and vectorizer...")
joblib.dump(model, "models/model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")
print("[OK] Model saved to models/model.pkl")
print("[OK] Vectorizer saved to models/vectorizer.pkl")

# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig("images/confusion_matrix_new.png")
print("[OK] Confusion matrix saved to images/confusion_matrix_new.png")
