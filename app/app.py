# app/app.py
import streamlit as st
import pandas as pd
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from utils import load_sentiment_model, predict_batch
from summarizer import Summarizer
from insights import recurring_issues, satisfaction_trend

st.set_page_config(layout="wide", page_title="Customer Feedback Analyzer")

st.title("🧠 Intelligent Customer Feedback Analyzer")

uploaded = st.file_uploader("Upload feedback CSV (must contain column 'feedback_text')", type=["csv"])
use_example = st.button("Use example simulated dataset")

data_path = None
if uploaded:
    df = pd.read_csv(uploaded)
    st.success(f"Loaded {len(df)} rows")
else:
    if use_example:
        example = Path(__file__).parents[1] / "data" / "simulated_feedback.csv"
        if not example.exists():
            st.error("Simulated dataset not found. Run src/sim_data.py first.")
            st.stop()
        df = pd.read_csv(example)
        st.success(f"Loaded example dataset ({len(df)} rows)")
    else:
        st.info("Upload a CSV or press 'Use example simulated dataset'.")
        st.stop()

# preprocessing quick preview
if 'cleaned_text' not in df.columns:
    st.write("Running quick preprocessing on uploaded data (light).")
    from data_prep import clean_text
    df['cleaned_text'] = df['feedback_text'].astype(str).apply(clean_text)

# show sample
st.subheader("Sample feedback")
st.dataframe(df[['feedback_text','cleaned_text']].head(10))

# load models (lazy)
if st.button("Run Sentiment Analysis & Summarization"):
    with st.spinner("Loading models... (may take ~1 minute)"):
        sentiment_nlp = load_sentiment_model(model_dir="../models/sentiment_model")
        summarizer = Summarizer(model_name="t5-small")
    st.success("Models loaded")

    # run sentiment in batches
    texts = df['cleaned_text'].astype(str).tolist()
    st.info("Running sentiment predictions...")
    batch_size = 32
    preds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        p = predict_batch(batch, sentiment_nlp)
        preds.extend(p)
    df['predicted_sentiment'] = [p['label'] for p in preds]
    df['sentiment_score'] = [p['score'] for p in preds]

    st.info("Generating summaries (short)...")
    short_summaries = []
    for i, t in enumerate(df['feedback_text'].astype(str).tolist()):
        short_summaries.append(summarizer.summarize(t, max_length=30, min_length=8))
    df['summary_short'] = short_summaries

    st.subheader("Results preview")
    st.dataframe(df[['feedback_text','predicted_sentiment','sentiment_score','summary_short']].head(20))

    # insights
    st.subheader("Insights")
    st.info("Generating recurring issues wordcloud and satisfaction forecast...")
    recurring = recurring_issues("../data/cleaned_feedback.csv", top_n=30, out_dir="../reports")
    st.image("../reports/recurring_issues_wordcloud.png", caption="Recurring terms (TF-IDF)")
    forecast = satisfaction_trend("../data/cleaned_feedback.csv", out_dir="../reports")
    if forecast is not None:
        st.image("../reports/satisfaction_forecast.png", caption="Satisfaction forecast (next 30 days)")

    # download processed results
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("Download results CSV", data=csv, file_name="feedback_results.csv", mime="text/csv")
