import streamlit as st
import joblib

# Load model
model = joblib.load("model.pkl")

# Set background color
st.markdown(
    """
    <style>
    body {
        background-color: #FFC0CB;  /* baby pink */
    }
    .question-box {
        background-color: #FFB6C1;  /* slightly darker pink for boxes */
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("Decision Style Predictor")
st.markdown("---")

# Mapping for answers
answer_map = {"No": 0, "Sometimes": 1, "Yes": 2}

# Questions
questions = {
    "Do you take risks?": None,
    "Do you fear making mistakes?": None,
    "Do you change your mind a lot?": None,
    "Do you make decisions quickly?": None,
    "Do you use logic over emotion?": None
}

# Display questions in colored boxes
X_new = []
for q in questions:
    st.markdown(f'<div class="question-box"><b>{q}</b></div>', unsafe_allow_html=True)
    ans = st.radio("", ["No", "Sometimes", "Yes"], index=1, key=q)
    X_new.append(answer_map[ans])

# Predict button
if st.button("Predict"):
    prediction = model.predict([X_new])
    st.success(f"**Predicted Decision Style:** {prediction[0]}")
