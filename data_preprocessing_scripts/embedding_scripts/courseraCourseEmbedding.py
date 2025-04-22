import json
import torch
from sentence_transformers import SentenceTransformer
import numpy as np

# Load SentenceTransformer model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)

# Load course data from an external JSON file
with open("data\courseraCourseList.json", "r", encoding="utf-8") as f:
    course_data = json.load(f)

# Extract course names
course_names = list(course_data.keys())

# Encode course names using the SentenceTransformer model
embeddings = model.encode(course_names, device=device)

# Prepare data with embeddings and links
output_data = [
    {
        "course": course_names[i],
        "embedding": embeddings[i].tolist(),
        "link": course_data[course_names[i]]["link"]
    }
    for i in range(len(course_names))
]

# Save embeddings to a JSON file
with open("coursera_course_embeddings.json", "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False, indent=4)

print("Embeddings generated and saved.")
