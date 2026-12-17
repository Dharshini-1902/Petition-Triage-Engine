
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
y = data["department"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create AI model
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("DEPARTMENT CLASSIFICATION MODEL")
print("--------------------------------")
print("Total dataset:", len(data))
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

joblib.dump(model, "models/department_model.pkl")

print("\nModel saved successfully!")

# Test new complaint
sample = ["Water pipe leakage near my house"]

result = model.predict(sample)

print("\nSample Complaint:", sample[0])
print("Predicted Department:", result[0])
