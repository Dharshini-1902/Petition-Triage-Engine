
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("dataset/complaints.csv")

# Input and output
X = data["complaint"]
y = data["urgency"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create urgency prediction model
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("URGENCY PREDICTION MODEL")
print("-----------------------")
print("Total complaints:", len(data))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/urgency_model.pkl")

print("\nUrgency model saved successfully!")

# Test sample complaints
samples = [
    "Electric wire fallen on road",
    "Garbage collection is delayed",
    "Streetlight is not working"
]

print("\nSAMPLE PREDICTIONS")

for complaint in samples:
    result = model.predict([complaint])
    print(complaint, "->", result[0])

