import json
import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Load SentenceTransformer model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)

# Load JSON syllabus file
with open(r"work_program_dict.json", "r", encoding="utf-8") as f:
    syllabus = json.load(f)

# Flatten JSON structure into a list
data = []
for branch, years in syllabus.items():
    for year, categories in years.items():
        for category, courses in categories.items():
            for course in courses:
                data.append({"branch": branch, "year": year, "category": category, "course": course})

# Convert to DataFrame
df = pd.DataFrame(data)

# Generate embeddings in batches for efficiency
print("Generating embeddings...")
batch_size = 32  # You can adjust the batch size based on your GPU/CPU memory
embeddings = []

# Process in batches
for i in tqdm(range(0, len(df), batch_size)):
    batch = df.iloc[i:i + batch_size]
    sentences = ["Represent this academic course for retrieval: " + row["course"] for _, row in batch.iterrows()]
    batch_embeddings = model.encode(sentences, device=device, show_progress_bar=False)
    embeddings.extend(batch_embeddings)

# Add embeddings to DataFrame
df["embedding"] = embeddings

# Explicitly convert embeddings to lists to ensure JSON compatibility
df["embedding"] = df["embedding"].apply(lambda x: x.tolist() if isinstance(x, (torch.Tensor, np.ndarray)) else x)

# Save to JSON file
output_data = df.to_dict(orient="records")

# Handle JSON dumping with proper serialization
with open("college_courses_embeddings.json", "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False, indent=4)

print("Embeddings saved successfully!")
