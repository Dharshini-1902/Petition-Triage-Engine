
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load complaint dataset
data = pd.read_csv("dataset/complaints.csv")

# Load AI embedding model
print("Loading similarity model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Convert complaints into embeddings
complaints = data["complaint"].tolist()
embeddings = model.encode(complaints)

def check_duplicate(new_complaint, threshold=0.65):

    new_embedding = model.encode([new_complaint])

    similarities = cosine_similarity(
        new_embedding,
        embeddings
    )[0]

    best_index = similarities.argmax()
    best_score = similarities[best_index]

    if best_score >= threshold:
        print("\nSimilar complaint found!")
        print("Existing complaint:", complaints[best_index])
        print("Similarity:", round(float(best_score), 2))
    else:
        print("\nNo similar complaint found.")

# Test complaint
new_complaint = "Water pipe is leaking near my house"

print("\nNew Complaint:", new_complaint)

check_duplicate(new_complaint)

