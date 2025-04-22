import json
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load SentenceTransformer model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)

# Load saved embeddings
with open("nptel_course_embeddings.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Extract course data
courses = [entry['course'] for entry in data]
embeddings = [entry['embedding'] for entry in data]
disciplines = [entry['discipline'] for entry in data]
durations = [entry['duration'] for entry in data]
links = [entry['link'] for entry in data]
course_ids = [entry['course_id'] for entry in data]

# Convert embeddings to numpy array
embeddings = np.array(embeddings)

# Function to retrieve the closest courses based on a query
def retrieve_courses(query, top_k=20):
    # Encode the query to get its embedding
    query_embedding = model.encode([query], device=device)
    
    # Compute cosine similarity between the query and all course embeddings
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    
    # Get top_k most similar courses
    top_k_indices = similarities.argsort()[-top_k:][::-1]
    top_k_courses = [
        (courses[i], similarities[i], disciplines[i], durations[i], links[i], course_ids[i]) 
        for i in top_k_indices
    ]
    
    return top_k_courses

# Example usage
query = "Data Scientist"
top_courses = retrieve_courses(query, top_k=20)

print("Top matching courses:")
for course, similarity, discipline, duration, link, course_id in top_courses:
    print(f"Course: {course}")
    print(f"  Discipline: {discipline}")
    print(f"  Duration: {duration}")
    print(f"  Link: {link}")
    print(f"  Course ID: {course_id}")
    print(f"  Similarity: {similarity:.4f}")
    print()
