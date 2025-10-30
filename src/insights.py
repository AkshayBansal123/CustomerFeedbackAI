# src/insights.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from prophet import Prophet
import os

def recurring_issues(cleaned_csv, top_n=20, out_dir="../reports"):
    df = pd.read_csv(cleaned_csv)
    texts = df['cleaned_text'].astype(str).tolist()
    vectorizer = TfidfVectorizer(max_features=top_n, ngram_range=(1,2))
    X = vectorizer.fit_transform(texts)
    features = vectorizer.get_feature_names_out()
    # create a combined string of top features for wordcloud
    wc_text = " ".join(features)
    os.makedirs(out_dir, exist_ok=True)
    wc = WordCloud(width=800, height=400).generate(wc_text)
    plt.figure(figsize=(10,5))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis("off")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "recurring_issues_wordcloud.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved wordcloud to {out_path}")
    return features

def satisfaction_trend(cleaned_csv, out_dir="../reports"):
    df = pd.read_csv(cleaned_csv)
    # We need a date column and a numeric score; if satisfaction_score is present use it; else map labels
    if 'satisfaction_score' not in df.columns:
        df['satisfaction_score'] = df['label'].map({'positive':4.5,'neutral':3.5,'negative':2.0})
    df['date'] = pd.to_datetime(df['date'])
    ts = df.groupby(pd.Grouper(key='date', freq='D'))['satisfaction_score'].mean().reset_index().dropna()
    ts = ts.rename(columns={'date':'ds','satisfaction_score':'y'})
    os.makedirs(out_dir, exist_ok=True)
    if len(ts) < 10:
        print("Not enough time-series data for robust forecasting.")
        return None
    m = Prophet()
    m.fit(ts)
    future = m.make_future_dataframe(periods=30)
    forecast = m.predict(future)
    fig = m.plot(forecast)
    out_path = os.path.join(out_dir, "satisfaction_forecast.png")
    fig.savefig(out_path)
    print(f"Saved forecast to {out_path}")
    return forecast

if __name__ == "__main__":
    recurring_issues("../data/cleaned_feedback.csv")
    satisfaction_trend("../data/cleaned_feedback.csv")
