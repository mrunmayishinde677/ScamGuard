
import streamlit as st
import joblib
import pandas as pd

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ScamGuard | AI Message Security",
    page_icon="🛡️",
    layout="wide"
)

# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/best_svm_model.pkl")


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load the trained model: {e}")
    st.stop()


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1220;
    color: #F1F5F9;
}

.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: 800;
    color: #60A5FA;
    margin-bottom: 0;
}

.subtitle {
    text-align: center;
    color: #94A3B8;
    font-size: 18px;
    margin-bottom: 25px;
}

.section-title {
    color: #60A5FA;
    font-weight: 700;
}

div.stButton > button {
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background-color: #172337;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263B59;
}

textarea {
    border-radius: 12px !important;
}

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🛡️ ScamGuard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Scam Message Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Protect yourself from suspicious messages using "
    "Machine Learning and Natural Language Processing."
)

st.divider()


# ==========================================
# MESSAGE DETECTION
# ==========================================

st.header("🔍 Message Security Scanner")

st.write(
    "Enter an SMS or text message below. "
    "ScamGuard will analyse it using a trained "
    "Linear Support Vector Machine model."
)


def clear_message():
    st.session_state.message_input = ""


message = st.text_area(
    "Enter your message",
    placeholder=(
        "Example: Congratulations! You have won a prize. "
        "Click here to claim..."
    ),
    height=160,
    key="message_input"
)

st.caption(f"Characters entered: {len(message)}")


col1, col2 = st.columns(2)

with col1:
    check = st.button(
        "🔍 Analyse Message",
        type="primary",
        use_container_width=True
    )

with col2:
    st.button(
        "🗑️ Clear Message",
        on_click=clear_message,
        use_container_width=True
    )


# ==========================================
# PREDICTION RESULT
# ==========================================

if check:

    if not message.strip():

        st.warning("Please enter a message before analysing.")

    else:

        try:
            prediction = model.predict([message])[0]

            st.divider()
            st.header("📊 Analysis Result")

            if prediction == 1:

                st.error("🚨 Suspicious / Spam Message")

                st.write(
                    "The model identified patterns commonly "
                    "associated with spam or suspicious messages."
                )

                st.warning(
                    "Be careful before clicking links, "
                    "sharing personal information or responding."
                )

            else:

                st.success("✅ Likely Genuine Message")

                st.write(
                    "The model did not identify strong "
                    "spam patterns in this message."
                )

                st.info(
                    "Still verify unknown senders and "
                    "unexpected requests independently."
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ==========================================
# MODEL PERFORMANCE
# ==========================================

st.divider()

st.header("📈 Model Performance Dashboard")

st.write(
    "Evaluation results of the trained Linear Support "
    "Vector Machine (SVM) model on the test dataset."
)


col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Accuracy", "98.30%")

with col2:
    st.metric("Precision", "98.51%")

with col3:
    st.metric("Recall", "88.59%")

with col4:
    st.metric("F1-Score", "93.29%")


# ==========================================
# PERFORMANCE GRAPH
# ==========================================

st.subheader("Performance Metrics Visualization")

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


# ==========================================
# CONFUSION MATRIX
# ==========================================

st.subheader("Confusion Matrix")

st.write(
    "The confusion matrix compares actual message "
    "categories with the model's predictions."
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
    "Total test messages: 1,115 | "
    "Values represent the number of messages in each category."
)


# ==========================================
# ABOUT THE PROJECT
# ==========================================

st.divider()

st.header("ℹ️ About ScamGuard")

st.write("""
ScamGuard is a machine-learning-based message classification
system designed to identify suspicious and spam messages.

The project uses:

- Natural Language Processing (NLP)
- TF-IDF text feature extraction
- Linear Support Vector Machine (SVM)
- Python and Streamlit
""")

st.info(
    "Disclaimer: ScamGuard provides predictions based on "
    "learned patterns. It cannot guarantee that a message "
    "is safe. Always verify unknown senders and links."
)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    '<div class="footer">'
    '🛡️ ScamGuard | Machine Learning Project | 2026'
    '</div>',
    unsafe_allow_html=True
)


