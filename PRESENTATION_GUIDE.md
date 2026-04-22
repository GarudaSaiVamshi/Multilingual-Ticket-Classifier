# VIVA / PPT Guide

Use this flow with your provided PPT template.

## 1. Problem Understanding
- Global support teams receive high-volume multilingual tickets.
- Manual triage delays response and introduces inconsistency.
- Goal: automate prediction of `type`, `queue`, and `tags`.

## 2. Dataset & Targets
- Input: `subject`, `body`
- Outputs:
  - `type` (single-label)
  - `queue` (single-label)
  - `tag_1..tag_7` (multi-label)

## 3. Preprocessing Pipeline
- Null handling and text merge (`subject + body`)
- Cleaning: HTML/url/special chars removal, lowercasing
- Encoding:
  - `LabelEncoder` for `type`, `queue`
  - `MultiLabelBinarizer` for tags
- Word2Vec embedding generation

## 4. Modeling Approaches
- RNN, LSTM, GRU baselines
- Encoder-Decoder-style hierarchical head:
  - predicts `type` first
  - uses type context for `queue`
  - uses both for `tags`

## 5. Evaluation Strategy
- Holdout test split (unseen data)
- Metrics:
  - Accuracy/F1 for type and queue
  - Micro-F1 for tags
- Compare models and choose best deployment candidate

## 6. Deployment
- Streamlit UI for business users
- FastAPI endpoint for integration
- Artifact bundle: model + tokenizer + encoders

## 7. Business Insights
- Reduced manual triage workload
- Faster routing improves SLA adherence
- Better tag quality supports analytics and automation

## 8. Future Improvements
- Add language-specific preprocessing
- Move to multilingual transformers (mBERT/XLM-R)
- Handle class imbalance with focal loss/class weights
- Add monitoring and drift detection post-deployment

## 9. LinkedIn / Resume Summary
- Built multilingual hierarchical ticket classifier using deep learning.
- Implemented NLP preprocessing, Word2Vec embeddings, and multi-task outputs.
- Compared RNN/LSTM/GRU/encoder-decoder architectures.
- Deployed solution via Streamlit and FastAPI.
