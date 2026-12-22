
import streamlit as st
import joblib
from preprocessing import clean_text

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="ScamGuard | Message Detection",
    page_icon="🛡️",
    layout="centered"
)

# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------

@st.cache_resource
def load_model():
    return joblib.load("models/best_svm_model.pkl")

model = load_model()

# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #4F8BF9;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: gray;
}

div.stButton > button {
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# HEADER
# -------------------------------

st.markdown(
    '<div class="main-title">🛡️ ScamGuard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Powered Scam Message Detection System</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Identify suspicious SMS messages using "
    "Machine Learning and Natural Language Processing."
)

st.divider()

# -------------------------------
# MESSAGE INPUT
# -------------------------------

st.subheader("📩 Enter Your Message")

st.write(
    "Paste an SMS or text message below to check "
    "whether it contains patterns associated with spam."
)

def clear_message():
    st.session_state.message_input = ""

message = st.text_area(
    "Your message:",
    placeholder="Example: Congratulations! You have won a prize...",
    height=150,
    key="message_input"
)

st.caption(f"Characters entered: {len(message)}")

# -------------------------------
# BUTTONS
# -------------------------------

col1, col2 = st.columns(2)

with col1:
    check = st.button(
        "🔍 Check Message",
        type="primary",
        use_container_width=True
    )

with col2:
    st.button(
        "🗑️ Clear",
        on_click=clear_message,
        use_container_width=True
    )

# -------------------------------
# PREDICTION
# -------------------------------

if check:

    if not message.strip():

        st.warning("Please enter a message first.")

    else:

        prediction = model.predict([message])[0]

        st.divider()

        st.subheader("📊 Detection Result")

        if prediction == 1:

            st.error("⚠️ Suspicious / Spam Message")

            st.write(
                "The model identified patterns "
                "commonly associated with spam messages."
            )

        else:

            st.success("✅ Likely Genuine Message")

            st.write(
                "The model did not identify strong "
                "spam patterns in this message."
            )

# -------------------------------
# MODEL PERFORMANCE DASHBOARD
# -------------------------------

st.divider()

st.header("📊 Model Performance Dashboard")

st.write(
    "Performance of the trained Linear Support Vector Machine "
    "(SVM) model on the testing dataset."
)

# Performance metrics

col1, col2 = st.columns(2)

with col1:
    st.metric("Accuracy", "98.30%")

with col2:
    st.metric("Precision", "98.51%")

col3, col4 = st.columns(2)

with col3:
    st.metric("Recall", "88.59%")

with col4:
    st.metric("F1-Score", "93.29%")

st.divider()

# -------------------------------
# PERFORMANCE GRAPH
# -------------------------------

st.subheader("Performance Metrics Visualization")

import pandas as pd

performance_data = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
    "Score": [98.30, 98.51, 88.59, 93.29]
})

st.bar_chart(
    performance_data,
    x="Metric",
    y="Score",
    y_label="Percentage (%)"
)

st.caption(
    "Comparison of the four evaluation metrics "
    "for the trained Linear SVM model."
)

# Confusion matrix information


# -------------------------------
# CONFUSION MATRIX
# -------------------------------

st.subheader("Confusion Matrix")

st.write(
    "The matrix compares the actual message categories "
    "with the categories predicted by our model."
)

confusion_data = pd.DataFrame(
    [
        [964, 2],
        [17, 132]
    ],
    index=["Actual Genuine", "Actual Spam"],
    columns=["Predicted Genuine", "Predicted Spam"]
)

st.dataframe(
    confusion_data.style.background_gradient(
        cmap="Blues",
        axis=None
    ),
    use_container_width=True
)

st.caption(
    "Total test messages: 1,115"
)


st.caption(
    "Evaluation was performed on 1,115 test messages."
)

# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "ScamGuard | Machine Learning Project"
)

st.caption(
    "Disclaimer: Predictions are not guarantees. "
    "Always verify unknown senders, links and requests "
    "for personal information."
)

