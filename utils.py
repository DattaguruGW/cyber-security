"""
Step 9: Optional URL feature extraction.
Use these features if you extend the model to combine email TF-IDF + URL features.
"""


def url_features(url):
    """
    Extract simple URL-based features for phishing detection.
    Returns: [length, num_dots, has_at, has_https]
    """
    if not url or not str(url).strip():
        return [0, 0, 0, 0]
    url = str(url).strip()
    return [
        len(url),
        url.count("."),
        1 if "@" in url else 0,   # suspicious in URL
        1 if url.lower().startswith("https") else 0,
    ]
