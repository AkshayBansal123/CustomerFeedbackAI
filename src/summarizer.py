# src/summarizer.py
from transformers import T5ForConditionalGeneration, T5Tokenizer
import os

class Summarizer:
    def __init__(self, model_name="t5-small", device=-1):
        # device: -1 for CPU, 0 for GPU
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        # if GPU available and device==0, push to cuda (torch is used inside)
        import torch
        if device == 0 and torch.cuda.is_available():
            self.model = self.model.to("cuda")

    def summarize(self, text, max_length=60, min_length=15):
        input_text = "summarize: " + text.strip()
        inputs = self.tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)
        outputs = self.model.generate(inputs, max_length=max_length, min_length=min_length, num_beams=4, early_stopping=True)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    s = Summarizer()
    txt = "The product was great but delivery was late by two weeks and customer support didn't respond on time."
    print("Short:", s.summarize(txt, max_length=30, min_length=8))
    print("Detailed:", s.summarize(txt, max_length=90, min_length=20))
