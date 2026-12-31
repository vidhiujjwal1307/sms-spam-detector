from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Find the main project folder and dataset.
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_FOLDER / "data" / "spam.csv"
MODEL_FILE = PROJECT_FOLDER / "models" / "spam_model.joblib"

# The Kaggle CSV has v1 = label and v2 = message.
data = pd.read_csv(DATA_FILE, encoding="latin-1")
data = data[["v1", "v2"]].copy()
data.columns = ["label", "message"]
data = data.dropna()

# Split data before training so we can evaluate on unseen messages.
X_train, X_test, y_train, y_test = train_test_split(
    data["message"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"],
)

# Convert message text to TF-IDF features, then classify with Naive Bayes.
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB()),
])

model.fit(X_train, y_train)

# Print evaluation results.
predictions = model.predict(X_test)
print(classification_report(y_test, predictions, target_names=["ham", "spam"]))
print("Confusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))

# Save the trained pipeline for the app to use later.
MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_FILE)
print(f"Model saved to: {MODEL_FILE}")