import nltk

try:
    nltk.data.find("tokenizers/punkt_tab")
    print("Punkt tokenizer: Available")
except LookupError:
    print("Punkt tokenizer: Missing")

try:
    nltk.data.find("corpora/stopwords")
    print("Stopwords: Available")
except LookupError:
    print("Stopwords: Missing")