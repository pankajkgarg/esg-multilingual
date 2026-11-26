"""Macro-F1 of FinBERT-ESG and the multilingual drop-in on the human-labelled ESG-EN test split (1,000 sentences)."""
import csv, sys
from huggingface_hub import hf_hub_download
from sklearn.metrics import f1_score
from transformers import pipeline

LABELS = {"I": "None", "E": "Environmental", "S": "Social", "G": "Governance"}
rows = list(csv.DictReader(open(hf_hub_download("nowzero/ESG-EN", "data/test.csv", repo_type="dataset"), encoding="utf-8")))
gold = [LABELS[r["label"]] for r in rows]
texts = [r["sentence"] for r in rows]
device = 0 if len(sys.argv) < 2 else int(sys.argv[1])  # pass -1 for CPU

for model in ["yiyanghkust/finbert-esg", "northlight-ai/finbert-esg-multilingual-small"]:
    clf = pipeline("text-classification", model=model, device=device, truncation=True)
    pred = [p["label"] for p in clf(texts, batch_size=32)]
    print(f"{model}: macro-F1 {f1_score(gold, pred, average='macro'):.3f} (n={len(gold)})")
