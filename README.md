# AI-Based Phishing Detection System

Web app that classifies email text or URLs as **Phishing** or **Safe** using TF-IDF + Random Forest.

## Flow

1. User enters **Email text** or **URL**
2. **Text preprocessing** (lowercase, remove special chars, stopwords)
3. **Feature extraction** (TF-IDF)
4. **ML model** (Random Forest) prediction
5. **Result**: Phishing / Safe

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train model (uses email_dataset.csv)
python train_model.py

# 3. Run web dashboard
python app.py
```

Open **http://127.0.0.1:5000** and paste email content or a URL to check.

## Project modules (for report)

| Module | Description |
|--------|-------------|
| Dataset collection | `email_dataset.csv` (phishing=1, legitimate=0) |
| Preprocessing | `train_model.py` – `clean_text()` |
| Feature extraction | TF-IDF in `train_model.py` |
| Model training | Random Forest in `train_model.py` |
| Web interface | `app.py` + `templates/index.html` |
| Optional URL features | `utils.py` – `url_features()` |

## Dataset

- **Small**: Use `email_dataset.csv` (included).
- **Larger**: Download [Spam/Phishing datasets from Kaggle](https://www.kaggle.com/datasets), merge into same format:
  - `email_text` – raw email body
  - `label` – 1 = phishing, 0 = legitimate

## Viva / FAQ

- **Why TF-IDF?** Good for text classification; captures important terms and down-weights common ones.
- **Why Random Forest?** Robust, less overfitting, works well with TF-IDF, minimal tuning.
- **How to improve accuracy?** More data, try n-grams (already 1–2 in code), tune `max_features`, add URL features.
- **Overfitting?** Model fits training data too well and fails on new data; avoid with train/test split, more data, simpler model.
- **False positive in phishing?** Safe email wrongly marked as phishing; reduces trust; tune threshold or add features to reduce.

## Files

- `app.py` – Flask app and prediction route
- `train_model.py` – Preprocess, TF-IDF, train Random Forest, save `model.pkl` & `vectorizer.pkl`
- `templates/index.html` – Dashboard UI
- `utils.py` – Optional URL feature extraction
- `email_dataset.csv` – Sample dataset
- `requirements.txt` – Python dependencies
