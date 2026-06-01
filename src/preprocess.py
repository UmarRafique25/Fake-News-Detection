import re
import nltk
from nltk.corpus import stopwords

# Download NLTK data if needed
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

def clean_text(text):
    """
    Clean and preprocess text for NLP:
    - Convert to lowercase
    - Remove special characters
    - Remove stopwords
    - Return cleaned text
    """
    # Convert to lowercase
    text = text.lower()

    # Remove special characters (keep only letters and spaces)
    text = re.sub(r"[^a-zA-Z]", " ", text)

    # Split into words
    words = text.split()

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Join back into string
    return " ".join(words)
