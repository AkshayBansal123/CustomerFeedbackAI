# src/data_prep.py
import pandas as pd
import re
import nltk
import spacy
from nltk.corpus import stopwords
from pathlib import Path

nltk.download('stopwords')
nltk.download('wordnet')

# load small spacy model for lemmatization
try:
    nlp = spacy.load("en_core_web_sm")
except:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

STOP = set(stopwords.words('english'))

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # remove URLs, emails
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    # remove non-alphabetic characters except spaces
    text = re.sub(r"[^A-Za-z\s']", " ", text)
    # lowercase and strip
    text = text.lower().strip()
    # collapse multiple spaces
    text = re.sub(r"\s+", " ", text)
    # lemmatize with spaCy
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if token.text not in STOP and not token.is_punct and token.lemma_ != '-PRON-']
    return " ".join(tokens)

def preprocess(in_path: str, out_path: str):
    df = pd.read_csv(in_path)
    # drop rows with empty feedback_text
    df = df.dropna(subset=['feedback_text'])
    # remove duplicates
    df = df.drop_duplicates(subset=['feedback_text'])
    df['cleaned_text'] = df['feedback_text'].apply(clean_text)
    # if cleaned_text becomes empty, fill with original short summary
    df['cleaned_text'] = df['cleaned_text'].apply(lambda x: x if x.strip()!="" else "no_content")
    df.to_csv(out_path, index=False)
    print(f"Preprocessed {len(df)} rows. Saved to {out_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../data/simulated_feedback.csv")
    parser.add_argument("--output", default="../data/cleaned_feedback.csv")
    args = parser.parse_args()
    preprocess(args.input, args.output)
