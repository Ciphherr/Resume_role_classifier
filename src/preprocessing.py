# src/preprocessing.py
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure required NLTK data is downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Initialize global tools
STOPWORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def clean_text(text: str) -> str:
    """
    Cleans and normalizes resume text for feature extraction.
    Steps:
    1. Lowercase text
    2. Remove emails, URLs, numbers, and special characters
    3. Remove stopwords
    4. Lemmatize words
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove emails, URLs, numbers, and non-letter chars
    text = re.sub(r'\S+@\S+', ' ', text)            # remove emails
    text = re.sub(r'http\S+|www\S+', ' ', text)     # remove URLs
    text = re.sub(r'\d+', ' ', text)                # remove numbers
    text = re.sub(r'[^a-z\s]', ' ', text)           # keep only letters
    text = re.sub(r'\s+', ' ', text).strip()        # normalize spaces

    # Tokenize and clean stopwords
    tokens = [t for t in text.split() if t not in STOPWORDS]

    # Lemmatize each token
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    # Rejoin to single string
    return " ".join(tokens)
