# src/sim_data.py
import random
import pandas as pd
from datetime import datetime, timedelta

POS = [
    "Loved the product, excellent quality and fast delivery.",
    "Great customer service — quick resolution and friendly staff.",
    "Very satisfied. The product exceeded my expectations.",
    "Amazing! Will buy again."
]
NEG = [
    "Terrible experience, product arrived damaged and support was slow.",
    "Delivery delayed by weeks. Not happy with the service.",
    "Product quality is poor and not as described.",
    "I requested a refund and it's still pending."
]
NEU = [
    "Received the product. No issues but nothing special.",
    "Average experience, delivery was okay.",
    "I have no strong feelings either way.",
    "Product matches description, neutral."
]

sources = ["email", "chat", "twitter", "facebook", "webform"]

def generate_record(i):
    sentiment = random.choices(["positive","negative","neutral"], weights=[0.45,0.35,0.20])[0]
    if sentiment == "positive":
        text = random.choice(POS)
        score = random.uniform(4.0, 5.0)
    elif sentiment == "negative":
        text = random.choice(NEG)
        score = random.uniform(1.0, 2.9)
    else:
        text = random.choice(NEU)
        score = random.uniform(3.0, 3.9)
    # add some noise
    noise = ["", "!!", " Please help.", " 😕", " 👍", " The package was okay."]
    text = text + random.choice(noise)
    date = datetime.now() - timedelta(days=random.randint(0,90))
    return {
        "id": i,
        "customer_name": f"User_{random.randint(1,300)}",
        "source": random.choice(sources),
        "feedback_text": text,
        "date": date.strftime("%Y-%m-%d"),
        "satisfaction_score": round(score,2),
        "label": sentiment
    }

def create_dataset(n=2000, path="../data/simulated_feedback.csv"):
    rows = [generate_record(i) for i in range(1, n+1)]
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} records to {path}")

if __name__ == "__main__":
    create_dataset()
