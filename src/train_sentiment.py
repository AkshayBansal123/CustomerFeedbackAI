# src/train_sentiment.py
import os
import pandas as pd
import numpy as np
from datasets import Dataset, ClassLabel, DatasetDict
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, TrainingArguments, Trainer
import evaluate
import torch

LABEL_MAP = {"negative":0,"neutral":1,"positive":2}

def prepare_hf_dataset(csv_path):
    df = pd.read_csv(csv_path)
    # ensure labels exist; if not, derive from satisfaction_score
    if 'label' not in df.columns:
        df['label'] = df['satisfaction_score'].apply(lambda s: 'positive' if s>=4 else ('negative' if s<3 else 'neutral'))
    df = df[['cleaned_text','label']].rename(columns={'cleaned_text':'text'})
    df['label_id'] = df['label'].map(LABEL_MAP)
    ds = Dataset.from_pandas(df)
    # shuffle and split
    ds = ds.train_test_split(test_size=0.2, seed=42)
    return ds

def tokenize(batch, tokenizer):
    return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=128)

def compute_metrics(pred):
    metric = evaluate.load("f1")
    logits, labels = pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean()
    precision = evaluate.load("precision")
    recall = evaluate.load("recall")
    f1 = evaluate.load("f1")
    return {
        "accuracy": acc,
        "precision_macro": precision.compute(predictions=preds, references=labels, average="macro")["precision"],
        "recall_macro": recall.compute(predictions=preds, references=labels, average="macro")["recall"],
        "f1_macro": f1.compute(predictions=preds, references=labels, average="macro")["f1"]
    }

def train(csv_path="../data/cleaned_feedback.csv", model_out_dir="../models/sentiment_model", epochs=3):
    ds = prepare_hf_dataset(csv_path)
    tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
    tokenized = ds.map(lambda batch: tokenize(batch, tokenizer), batched=True)
    tokenized = tokenized.remove_columns(['text','label'])
    tokenized.set_format(type='torch', columns=['input_ids','attention_mask','label_id'])
    model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=3)

    args = TrainingArguments(
        output_dir="./tmp_trainer",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=epochs,
        weight_decay=0.01,
        logging_steps=50,
        push_to_hub=False,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro"
    )

    # adjust label name
    def compute_metrics_trainer(eval_pred):
        return compute_metrics(eval_pred)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized['train'],
        eval_dataset=tokenized['test'],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_trainer
    )

    trainer.train()
    os.makedirs(model_out_dir, exist_ok=True)
    trainer.save_model(model_out_dir)
    print(f"Saved model to {model_out_dir}")

if __name__ == "__main__":
    train()
