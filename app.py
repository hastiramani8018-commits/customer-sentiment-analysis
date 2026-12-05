import streamlit as st
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Sentiment Analysis",
    page_icon="😊",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #202d46);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #ffffff;
    padding: 15px;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 17px;
    margin-bottom: 30px;
}

.result-card {
    background: #26364f;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
    border: 1px solid #475569;
}

.result-positive {
    color: #4ade80;
    font-size: 27px;
    font-weight: bold;
}

.result-negative {
    color: #fb7185;
    font-size: 27px;
    font-weight: bold;
}

div.stButton > button {
    background: #6366f1;
    color: white;
    border-radius: 10px;
    border: none;
    height: 45px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: #818cf8;
    color: white;
}

div[data-testid="stSelectbox"] label {
    color: white !important;
    font-weight: bold !important;
}

/* Write your review here heading */
.stTextArea label {
    color: white !important;
    font-weight: bold !important;
}

/* Text area placeholder */
.stTextArea textarea::placeholder {
    color: black !important;
    opacity: 1 !important;
}


textarea {
    color: black !important;
    -webkit-text-fill-color: black !important;
    background-color: white !important;
}

textarea::placeholder {
    color: gray !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("sentiment_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("😊 Sentiment AI")

    st.write("Customer Sentiment Analysis")

    st.divider()

    st.subheader("About Project")

    st.write(
        "This application uses Machine Learning "
        "to identify whether a customer review "
        "is Positive or Negative."
    )

    st.divider()

    st.subheader("Technologies Used")

    st.write("🐍 Python")
    st.write("🤖 Machine Learning")
    st.write("📊 Scikit-learn")
    st.write("🌐 Streamlit")

    st.divider()

   

# ---------------- MAIN HEADER ----------------
st.markdown(
    '<div class="main-title">😊 Customer Sentiment Analysis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI Powered Customer Review Analysis</div>',
    unsafe_allow_html=True
)

# ---------------- INTRODUCTION ----------------
st.info(
    "Enter a customer review below and let "
    "Machine Learning predict its sentiment."
)

# ---------------- REVIEW INPUT ----------------
st.subheader("📝 Enter Customer Review")

examples = {
    "Choose an example": "",
    "Positive Review": "This product is amazing. I really love it!",
    "Negative Review": "This product is very bad. I hate it."
}

selected = st.selectbox(
    "Try a sample review:",
    list(examples.keys())
)

review = st.text_area(
    "Write your review here:",
    value=examples[selected],
    height=130,
    placeholder="Type your customer review..."
)

# ---------------- ANALYZE BUTTON ----------------
if st.button("🔍 Analyze Sentiment"):

    if not review.strip():

        st.warning("Please enter a customer review!")

    else:

        prediction = model.predict([review])[0]
        sentiment = str(prediction).strip().lower()

        st.divider()

        st.subheader("📊 Analysis Result")

        if sentiment == "positive":

            st.markdown("""
            <div class="result-card">
                <div class="result-positive">
                    😊 POSITIVE REVIEW
                </div>
                <p style="color:white;">
                    Customer sentiment is positive.
                </p>
            </div>
            """, unsafe_allow_html=True)

        elif sentiment == "negative":

            st.markdown("""
            <div class="result-card">
                <div class="result-negative">
                    😞 NEGATIVE REVIEW
                </div>
                <p style="color:white;">
                    Customer sentiment is negative.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.info(f"Predicted Sentiment: {prediction}")

        # Confidence score
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba([review])[0]
            confidence = max(probabilities) * 100

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(float(confidence / 100))

        st.caption(
            "Prediction generated using the trained Machine Learning model."
        )

# ---------------- FOOTER ----------------
st.divider()

st.markdown(
    "<center style='color:#cbd5e1;'>"
    "Customer Sentiment Analysis "
    "<br>Developed using Python, Machine Learning & Streamlit"
    "</center>",
    unsafe_allow_html=True
)