# ScamGuard – AI-Based Scam Message Detection

## Overview
ScamGuard is a machine learning-based application designed to classify text messages as **Scam** or **Genuine**. It uses Natural Language Processing (NLP) techniques and machine learning algorithms to identify potentially fraudulent messages.

## Features
- Classifies messages as Scam or Genuine.
- Simple and interactive Streamlit interface.
- Displays model performance metrics.
- Shows a confusion matrix.
- Accessible through a deployed web application.

## Technologies Used
- Python
- Streamlit
- Scikit-learn
- Pandas
- NLTK
- Matplotlib
- TF-IDF Vectorization
- Git and GitHub

## Machine Learning Workflow
1. Collect and label SMS messages.
2. Preprocess the text data.
3. Convert text into numerical features using TF-IDF.
4. Train machine learning classification models.
5. Evaluate model performance.
6. Deploy the application using Streamlit Community Cloud.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 98.30% |
| Precision | 98.51% |
| Recall | 88.59% |
| F1-score | 93.29% |

## Live Application
[Open ScamGuard](https://scamguard-jlf3f4ujpgrwqqww5gjham.streamlit.app/)

## Run Locally

Clone the repository:

```bash
git clone https://github.com/mrunmayishinde677/ScamGuard.git
cd ScamGuard
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Disclaimer
ScamGuard is an educational machine learning project. Its predictions are not guaranteed to identify every scam or fraudulent message. Users should independently verify suspicious messages and links.

## Author
Developed as a machine learning and natural language processing project.

