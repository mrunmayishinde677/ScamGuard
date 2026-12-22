import re
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

nltk.download("punkt_tab")
nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

for word in ["not", "no", "nor"]:
    stop_words.discard(word)


def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " urltoken ",
        text
    )

    words = word_tokenize(text)

    words = [
        word for word in words
        if word.isalnum()
        and word not in stop_words
    ]

    return " ".join(words)