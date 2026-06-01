
import streamlit as st
import joblib
import re
import nltk
import numpy as np
from nltk.corpus import stopwords

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

# -----------------------------
# NLTK DOWNLOADS
# -----------------------------
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

# -----------------------------
# LOAD MODEL
# -----------------------------
def load_files():
    model = joblib.load("models/model.pkl")
    vectorizer = joblib.load("models/vectorizer.pkl")
    return model, vectorizer

try:
    model, vectorizer = load_files()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# -----------------------------
# STOPWORDS
# -----------------------------
stop_words = set(stopwords.words("english"))

# -----------------------------
# TEXT CLEANING
# -----------------------------
def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict_news(news_text):

    cleaned = clean_text(news_text)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    try:
        probabilities = model.predict_proba(vector)[0]
        confidence = np.max(probabilities) * 100
    except:
        confidence = 0

    return prediction, confidence

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>

.title {
    text-align:center;
    font-size:40px;
    font-weight:bold;
}

.subtitle {
    text-align:center;
    color:gray;
    margin-bottom:30px;
}

.result-box {
    padding:20px;
    border-radius:10px;
    margin-top:20px;
    text-align:center;
    font-size:24px;
    font-weight:bold;
}

.fake {
    background:#ffdddd;
    color:#b30000;
}

.real {
    background:#ddffdd;
    color:#006600;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# TITLE
# -----------------------------
st.markdown(
    '<div class="title">📰 Fake News Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Detect whether a news article is Fake or Real using Machine Learning</div>',
    unsafe_allow_html=True
)

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("About Project")

st.sidebar.info(
    """
This project uses:

• NLP Preprocessing

• TF-IDF Vectorization

• Machine Learning Classification

Predictions:

✅ Real News

❌ Fake News
"""
)

# -----------------------------
# INPUT
# -----------------------------
news_input = st.text_area(
    "Enter News Article Text",
    height=250,
    placeholder="Paste news article here..."
)

# -----------------------------
# PREDICT
# -----------------------------
if st.button("Predict News"):

    if news_input.strip() == "":
        st.warning("Please enter a news article.")
    else:

        prediction, confidence = predict_news(news_input)

        # DEBUG OUTPUT
        st.write("Prediction Value:", prediction)

        # LABEL MAPPING
        # 0 = Fake News, 1 = Real News
        if prediction == 0:

            st.markdown(
                f"""
                <div class="result-box fake">
                ❌ Fake News
                <br><br>
                Confidence: {confidence:.2f}%
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f"""
                <div class="result-box real">
                ✅ Real News
                <br><br>
                Confidence: {confidence:.2f}%
                </div>
                """,
                unsafe_allow_html=True
            )

# -----------------------------
# SAMPLE ARTICLE
# -----------------------------
st.markdown("---")

st.subheader("Example Article")

sample = """
The government announced new economic reforms aimed at improving employment opportunities and stabilizing inflation rates across the country.
"""

st.code(sample)

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.caption("Developed using Streamlit, NLP, and Machine Learning")
