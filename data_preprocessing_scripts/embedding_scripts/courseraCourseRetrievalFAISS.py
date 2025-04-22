import json
import torch
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

# Load SentenceTransformer model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)

# Load the saved FAISS index
index = faiss.read_index('faiss_coursera_courses.index')

# Load course metadata
with open('faiss_coursera_metadata.json', 'r', encoding='utf-8') as f:
    course_metadata = json.load(f)

# Get list of course names for index mapping
course_names = list(course_metadata.keys())

def retrieve_courses(query, top_k=20):
    # Generate query embedding
    query_embedding = model.encode([query], device=device)
    query_embedding = np.array(query_embedding).astype('float32').reshape(1, -1)
    
    # Search using FAISS
    distances, indices = index.search(query_embedding, top_k)
    
    # Create list of course information
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        course_name = course_names[idx]
        results.append({
            'course': course_name,
            'link': course_metadata[course_name],
            'similarity': 1 / (1 + float(dist))  # Convert distance to similarity score
        })
    
    return results

# Example usage
query = "3D modelling"
top_courses = retrieve_courses(query, top_k=20)

print("\nTop matching courses:")
for result in top_courses:
    print(f"Course: {result['course']}")
    print(f"Link: {result['link']}")
    print(f"Similarity: {result['similarity']:.4f}")
    print()