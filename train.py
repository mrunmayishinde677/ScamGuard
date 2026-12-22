
import pandas as pd


# Load dataset
data = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    names=["label", "message"]
)

print(data.head())
data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})
X = data["message"]
y = data["label"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from preprocessing import clean_text

nb_pipeline = Pipeline([

    ("tfidf", TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=2
    )),

    ("model", MultinomialNB(alpha=0.5))

])

nb_pipeline.fit(X_train, y_train)

print("Naive Bayes model trained successfully!")
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Predict test messages
y_pred = nb_pipeline.predict(X_test)

# Calculate performance
print("\nMODEL EVALUATION")

print("Accuracy:",
      accuracy_score(y_test, y_pred))

print("Precision:",
      precision_score(y_test, y_pred))

print("Recall:",
      recall_score(y_test, y_pred))

print("F1 Score:",
      f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Genuine", "Spam"]
))

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Make predictions using the test dataset
y_pred = nb_pipeline.predict(X_test)

# Calculate evaluation metrics
print("\n========== NAIVE BAYES EVALUATION ==========")

print("\nAccuracy:",
      accuracy_score(y_test, y_pred))

print("\nPrecision:",
      precision_score(y_test, y_pred))

print("\nRecall:",
      recall_score(y_test, y_pred))

print("\nF1 Score:",
      f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Genuine", "Spam"]
))


# =====================================
# LOGISTIC REGRESSION MODEL
# =====================================

lr_pipeline = Pipeline([

    ("tfidf", TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=2
    )),

    ("model", LogisticRegression(
        max_iter=1000
    ))

])

# Train the model
lr_pipeline.fit(X_train, y_train)

print("\nLogistic Regression model trained successfully!")

# Make predictions
lr_pred = lr_pipeline.predict(X_test)

# Evaluate model
print("\n========== LOGISTIC REGRESSION EVALUATION ==========")

print("Accuracy:",
      accuracy_score(y_test, lr_pred))

print("Precision:",
      precision_score(y_test, lr_pred))

print("Recall:",
      recall_score(y_test, lr_pred))

print("F1 Score:",
      f1_score(y_test, lr_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    lr_pred,
    target_names=["Genuine", "Spam"]
))

# =====================================
# LINEAR SVM MODEL
# =====================================

svm_pipeline = Pipeline([

    ("tfidf", TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=2
    )),

    ("model", LinearSVC(
        max_iter=2000,
        random_state=42
    ))

])

# Train the model
svm_pipeline.fit(X_train, y_train)

print("\nLinear SVM model trained successfully!")

# Make predictions
svm_pred = svm_pipeline.predict(X_test)

# Evaluate model
print("\n========== LINEAR SVM EVALUATION ==========")

print("Accuracy:",
      accuracy_score(y_test, svm_pred))

print("Precision:",
      precision_score(y_test, svm_pred))

print("Recall:",
      recall_score(y_test, svm_pred))

print("F1 Score:",
      f1_score(y_test, svm_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, svm_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    svm_pred,
    target_names=["Genuine", "Spam"]
))
import joblib
# =====================================
# SAVING THE BEST MODEL
# =====================================

joblib.dump(
    svm_pipeline,
    "models/best_svm_model.pkl"
)

print("\nBest model saved successfully!")
