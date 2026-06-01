import joblib
import sys
from preprocess import clean_text

def predict_news(text):
    """
    Predict if news is fake or real

    Args:
        text (str): News article text

    Returns:
        prediction (int): 0 = Fake, 1 = Real
        confidence (float): Confidence percentage (0-100)
    """
    # Load model and vectorizer
    model = joblib.load("../models/model.pkl")
    vectorizer = joblib.load("../models/vectorizer.pkl")

    # Clean text
    cleaned = clean_text(text)

    # Vectorize
    vector = vectorizer.transform([cleaned])

    # Predict
    prediction = model.predict(vector)[0]

    # Get confidence
    try:
        probabilities = model.predict_proba(vector)[0]
        confidence = max(probabilities) * 100
    except:
        confidence = 0

    return prediction, confidence

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py '<news text>'")
        print("Example: python predict.py 'The government announced new reforms'")
        sys.exit(1)

    news_text = sys.argv[1]
    prediction, confidence = predict_news(news_text)

    label = "FAKE NEWS" if prediction == 1 else "REAL NEWS"
    print(f"\nPrediction: {label}")
    print(f"Confidence: {confidence:.2f}%")
