import streamlit as st
import joblib
import re

# Load model and vectorizer
model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ----------------------------------
# Custom CSS Styling 🎨
# ----------------------------------
st.markdown("""
<style>
/* Background */
body, .main {
    background: linear-gradient(135deg, #f3e7ff 0%, #ffe3ed 50%, #daf6ff 100%);
    background-attachment: fixed;
}

.main {
    padding-top: 30px;
}

/* Title */
.title-text {
    font-size: 45px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 10px;
    background: -webkit-linear-gradient(45deg, #7c4dff, #ff4081, #ff7eb3);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Subtitle */
.sub-text {
    text-align: center;
    color: #4f4f4f;
    font-size: 17px;
    margin-bottom: 35px;
}

/* Text Area */
textarea {
    background: #ffffffd1 !important;
    border-radius: 14px !important;
    border: 2px solid #d4b8ff !important;
}

/* Button */
.stButton>button {
    background: linear-gradient(45deg, #7c4dff, #ff4081);
    color: white;
    font-weight: 600;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    border: none;
    box-shadow: 0px 4px 10px rgba(255, 82, 146, 0.3);
    transition: 0.2s ease;
}

.stButton>button:hover {
    background: linear-gradient(45deg, #9b6aff, #ff5c93);
    box-shadow: 0px 4px 15px rgba(255, 82, 146, 0.6);
    transform: scale(1.03);
}

/* Result Card */
.result-box {
    padding: 1.2rem;
    border-radius: 12px;
    margin-top: 25px;
    font-size: 20px;
    font-weight: 600;
    animation: fadeIn 0.6s ease-in-out;
}

/* Animation */
@keyframes fadeIn {
    from {opacity: 0; transform: translateY(10px);}
    to {opacity: 1; transform: translateY(0);}
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# App UI
# ----------------------------------
st.markdown("<h1 class='title-text'>💬 Sentiment Analysis Web App</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-text'>Enter text below and let the me detect your mood 😊</p>", unsafe_allow_html=True)

user_input = st.text_area("Type your sentence here:")

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("⚠️ Please type a sentence to analyze.")
    else:
        cleaned = clean_text(user_input)
        text_vector = tfidf.transform([cleaned])
        prediction = model.predict(text_vector)[0]

        if prediction in [1, 4]:  # Positive
            st.markdown(
                "<div class='result-box' style='background-color:#e8f7e4; border-left:6px solid #2ecc71;'>"
                "✅ Positive Sentiment 😊</div>",
                unsafe_allow_html=True
            )
        else:  # Negative
            st.markdown(
                "<div class='result-box' style='background-color:#fdeaea; border-left:6px solid #e74c3c;'>"
                "❌ Negative Sentiment 😞</div>",
                unsafe_allow_html=True
            )
