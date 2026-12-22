
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing import clean_text

# Sample messages
messages = [
    "Congratulations! You won a free prize.",
    "Claim your free reward now.",
    "Your bank account is active.",
    "Hey, are we meeting tomorrow?"
]

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    preprocessor=clean_text,
    ngram_range=(1, 2),
    min_df=1
)

# Convert messages into numerical features
features = tfidf.fit_transform(messages)

# Display results
print("Numerical feature matrix:")
print(features.toarray())

print("\nWords learned by TF-IDF:")
print(tfidf.get_feature_names_out())

print("\nMatrix shape:")
print(features.shape)
