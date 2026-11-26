# esg-multilingual

A multilingual, MIT-licensed drop-in replacement for [FinBERT-ESG](https://huggingface.co/yiyanghkust/finbert-esg). It uses the same four labels (None, Environmental, Social, Governance), the same order and the same `pipeline` call.

| Human-labelled test set | FinBERT-ESG | esg-multilingual | macro-F1 gain |
|---|---:|---:|---:|
| English sustainability reports ([ESG-EN](https://huggingface.co/datasets/nowzero/ESG-EN), n=1,000) | 0.644 | **0.723** | +7.9 |
| Spanish news headlines ([esg-spanish-events](https://huggingface.co/datasets/DReggio/esg-spanish-events), n=1,468) | 0.222 | **0.756** | +53.4 |
| Korean ([twice_kr_esg_cls](https://huggingface.co/datasets/nmixx-fin/twice_kr_esg_cls), n=1,000, zero-shot) | 0.055 | **0.550** | +49.5 |

**DOI:** [10.57967/hf/11884](https://doi.org/10.57967/hf/11884) · **Model:** [northlight-ai/finbert-esg-multilingual-small](https://huggingface.co/northlight-ai/finbert-esg-multilingual-small) · **Try it in your browser:** [demo Space](https://huggingface.co/spaces/northlight-ai/esg-multilingual-demo)

## One-line swap

```python
from transformers import pipeline
# before: pipeline("text-classification", model="yiyanghkust/finbert-esg")
clf = pipeline("text-classification", model="northlight-ai/finbert-esg-multilingual-small")
clf("The company reduced its Scope 1 emissions by 12% in 2023.")  # [{'label': 'Environmental', ...}]
```

The architecture is ModernBERT, so code that hard-codes `BertTokenizer` or `BertForSequenceClassification` must switch to the `Auto` classes. An int8 ONNX file (268 MB) is included for transformers.js (`dtype: "q8"`).

## Reproduce the English score

```bash
pip install transformers torch scikit-learn huggingface_hub
python eval_en.py      # GPU 0; pass -1 for CPU
```

Prints macro-F1 0.644 for FinBERT-ESG and 0.723 for this model. Confidence intervals, the Spanish and Korean evaluation, training data and limitations are on the [model card](https://huggingface.co/northlight-ai/finbert-esg-multilingual-small).

## Citation

```bibtex
@misc{garg2026finbertesgmultilingual,
  author    = {Garg, Pankaj},
  title     = {finbert-esg-multilingual-small: A Multilingual, MIT-Licensed Drop-in Replacement for FinBERT-ESG},
  year      = {2026},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/11884},
  url       = {https://huggingface.co/northlight-ai/finbert-esg-multilingual-small}
}
```

## Licence

Code: MIT. The model is MIT; see its card for data attribution. The evaluation sets are noncommercial and are downloaded, not redistributed.
