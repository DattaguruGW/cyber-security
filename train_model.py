"""
AI-Based Phishing Detection - Model Training
Step 3: Data Preprocessing + Step 4: Feature Extraction + Step 5: Train ML Model + Step 6: Save Model
"""
import pandas as pd
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Try nltk stopwords; fallback to minimal list if not available
try:
    import nltk
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "must", "shall", "can", "need", "dare",
        "to", "of", "in", "for", "on", "with", "at", "by", "from", "as",
        "into", "through", "during", "before", "after", "above", "below",
    }


def clean_text(text):
    """Step 3: Preprocessing - lowercase, remove special chars, remove stopwords."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


def main():
    # Load dataset (support both email_dataset.csv and cybersecurity.csv format)
    try:
        data = pd.read_csv("email_dataset.csv")
    except FileNotFoundError:
        # Fallback: parse cybersecurity.csv (quoted rows with "text,label")
        rows = []
        with open("cybersecurity.csv", "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        for line in lines[1:]:
            line = line.strip().strip('"')
            if not line:
                continue
            last_comma = line.rfind(",")
            if last_comma == -1:
                continue
            text, label = line[:last_comma].strip(), line[last_comma + 1 :].strip()
            if label in ("0", "1"):
                rows.append({"email_text": text, "label": int(label)})
        data = pd.DataFrame(rows)

    if "email_text" not in data.columns or "label" not in data.columns:
        # Assume first column is text, second is label
        data.columns = ["email_text", "label"]
    data = data.dropna(subset=["email_text", "label"])
    data["label"] = data["label"].astype(int)

    print("Dataset shape:", data.shape)
    print("Class distribution:\n", data["label"].value_counts())

    # Preprocessing
    data["cleaned"] = data["email_text"].apply(clean_text)
    X_text = data["cleaned"]
    y = data["label"]

    # Feature extraction - TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1)
    X = vectorizer.fit_transform(X_text)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print("\nAccuracy:", round(acc * 100, 2), "%")
    print("\nClassification Report:\n", classification_report(y_test, pred, target_names=["Safe", "Phishing"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

    # Save model and vectorizer
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    print("\nSaved model.pkl and vectorizer.pkl")


if __name__ == "__main__":
    main()
