"""
AI-Based Phishing Detection - Web Dashboard
Step 7: Flask app - Email/URL input -> Preprocess -> Model Prediction -> Display Result
"""
import re
import os
import logging
from flask import Flask, render_template, request

# Quiet console (no development server warning, minimal request logs)
logging.basicConfig(level=logging.WARNING)
logging.getLogger("werkzeug").setLevel(logging.ERROR)

app = Flask(__name__)

MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"
model = None
vectorizer = None
_artifacts_loaded = False


def load_artifacts():
    global model, vectorizer, _artifacts_loaded
    if _artifacts_loaded:
        return model is not None and vectorizer is not None
    _artifacts_loaded = True
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        try:
            import pickle
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            with open(VECTORIZER_PATH, "rb") as f:
                vectorizer = pickle.load(f)
        except Exception:
            model = None
            vectorizer = None
    return model is not None and vectorizer is not None


def clean_text(text):
    """Same preprocessing as training."""
    if not text or not str(text).strip():
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    tokens = text.split()
    return " ".join(t for t in tokens if len(t) > 1)


def url_features(url):
    """Step 9: Optional URL features - length, dots, @, https."""
    if not url or not str(url).strip():
        return []
    url = str(url).strip()
    return [
        len(url),
        url.count("."),
        1 if "@" in url else 0,
        1 if url.lower().startswith("https") else 0,
    ]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    result_type = "safe"
    email_value = (request.form.get("email") or "").strip() if request.method == "POST" else ""
    try:
        if not load_artifacts():
            return render_template(
                "index.html",
                result="Model not found. Run: python train_model.py first.",
                result_type="error",
                email_value=email_value,
            )

        if request.method == "POST":
            if not email_value:
                return render_template(
                    "index.html",
                    result="Please enter an email or URL to check.",
                    result_type="error",
                    email_value="",
                )
            cleaned = clean_text(email_value)
            if not cleaned and email_value:
                cleaned = email_value.lower()
            X = vectorizer.transform([cleaned])
            prediction = model.predict(X)[0]
            if prediction == 1:
                result = "Phishing detected"
                result_type = "phishing"
            else:
                result = "Safe"
                result_type = "safe"

        return render_template(
            "index.html",
            result=result,
            result_type=result_type,
            email_value=email_value,
        )
    except Exception as e:
        return render_template(
            "index.html",
            result=f"Something went wrong. Please try again. ({type(e).__name__})",
            result_type="error",
            email_value=request.form.get("email", "") if request.method == "POST" else "",
        )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    load_artifacts()
    print("Phishing Detection Server running at http://127.0.0.1:{}".format(port))
    print("Press Ctrl+C to stop.")
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
