# Multilingual Hierarchical Ticket Classification

End-to-end project for multilingual support-ticket routing using NLP and deep learning.

## What This Project Covers
- Text preprocessing (`subject + body` cleaning)
- Target encoding for hierarchical outputs:
  - `type` (single-label)
  - `queue` (single-label)
  - `tag_1 ... tag_7` (multi-label)
- Embedding training (Gensim):
  - `FastText` (default)
  - `Word2Vec` (optional baseline)
- Deep learning models (TensorFlow/Keras):
  - `rnn`
  - `lstm`
  - `gru`
  - `encoder_decoder` (hierarchical output heads)
- Evaluation on unseen test split
- Deployment stubs:
  - Streamlit app UI
  - FastAPI app

## Dataset
Kaggle source:
https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets/data

Expected columns:
- `subject`
- `body`
- `type`
- `queue`
- `tag_1` ... `tag_7`

Optional columns (future scope):
- `priority`
- `language`
- `business_type`

## Setup
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Train
```bash
python -m src.train --data_path aa_dataset-tickets-multi-lang-5-2-50-version.xls --model_type encoder_decoder --embedding_model fasttext --epochs 8 --batch_size 64
```

Options:
- `--model_type`: `rnn|lstm|gru|encoder_decoder`
- `--embedding_model`: `fasttext|word2vec`
- `--max_words`: vocab size (default 30000)
- `--max_len`: sequence length (default 120)
- `--embedding_dim`: embedding vector size (default 100)

Artifacts saved to `artifacts/`:
- `ticket_classifier.keras`
- `tokenizer.pkl`
- `label_encoder_type.joblib`
- `label_encoder_queue.joblib`
- `mlb_tags.joblib`
- `meta.json`

## Inference (CLI)
```bash
python -m src.infer --subject "Cannot login" --body "User gets 500 error on sign-in"
```

## Run Streamlit UI
```bash
streamlit run app_streamlit.py
```

## Run API
```bash
uvicorn api_fastapi:app --reload --port 8000
```

## Suggested Resume/LinkedIn Points
- Built multilingual NLP pipeline for hierarchical ticket classification.
- Added FastText embedding support for robust handling of OOV/subword-like vocabulary.
- Compared RNN/LSTM/GRU/Encoder-Decoder architectures.
- Implemented multi-task model for type, queue, and multi-label tags.
- Deployed solution with Streamlit and FastAPI.

## Suggested Next Improvements
- Add language detection and language-specific preprocessing.
- Use pre-trained multilingual transformers (e.g. XLM-R, mBERT).
- Introduce class-weighting/focal loss for imbalanced labels.
- Add experiment tracking (MLflow/W&B).
