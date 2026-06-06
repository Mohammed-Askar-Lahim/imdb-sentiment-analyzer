# 🎬 IMDb Sentiment Analyzer

> NLP Assignment 3 — Transformer-Based Sentiment Analysis System

## 🌐 Live Demo
👉 [Try it live here](https://huggingface.co/spaces/askerson89/imdb-sentiment-analyzer)

## 📌 Overview
A fully deployed NLP system that classifies movie reviews as 
**Positive** or **Negative** using a fine-tuned DistilBERT 
transformer model trained on the IMDb dataset.

## 🏆 Results
| Metric    | Score  |
|-----------|--------|
| Accuracy  | 89.90% |
| F1 Score  | 90.15% |
| Precision | 89.53% |
| Recall    | 90.77% |

## 🤖 Model
- **Architecture:** DistilBERT (distilbert-base-uncased)
- **Parameters:** 66 million
- **Fine-tuned on:** IMDb Movie Reviews
- **Task:** Binary Sentiment Classification
- **Hosted at:** [HuggingFace Model Hub](https://huggingface.co/askerson89/imdb-distilbert-sentiment)

## 📊 Training Details
| Hyperparameter | Value  |
|----------------|--------|
| Epochs         | 3      |
| Learning Rate  | 2e-5   |
| Batch Size     | 16     |
| Max Seq Length | 256    |
| Optimizer      | AdamW  |
| Train Size     | 8,000  |

## 🛠️ Tech Stack
- **Model:** DistilBERT (HuggingFace Transformers)
- **Frontend:** Gradio
- **Deployment:** HuggingFace Spaces (free)
- **Dataset:** IMDb Movie Reviews (50,000 reviews)
- **Training:** Google Colab T4 GPU

## 📁 Files
| File | Description |
|------|-------------|
| `app.py` | Gradio web application |
| `requirements.txt` | Python dependencies |
| `NLP_Assignment3_DistilBERT_IMDb.ipynb` | Full training notebook |

## ▶️ Run Locally
```bash
pip install -r requirements.txt
python app.py
```

## 📚 References
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [DistilBERT Paper](https://arxiv.org/abs/1910.01108)
- [IMDb Dataset](https://huggingface.co/datasets/stanfordnlp/imdb)
