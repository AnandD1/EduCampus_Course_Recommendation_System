import json
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load SentenceTransformer model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)

# Load saved embeddings
with open("college_courses_embeddings.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Extract course embeddings, metadata (course, branch, year, category)
courses = [entry['course'] for entry in data]
branches = [entry['branch'] for entry in data]
years = [entry['year'] for entry in data]
categories = [entry['category'] for entry in data]  # Ensure that 'category' is included in your data
embeddings = [entry['embedding'] for entry in data]

# Convert embeddings to numpy array
embeddings = np.array(embeddings)

# Function to retrieve the closest courses based on a query and filter by branch
def retrieve_courses(query, branch=None, top_k=20):
    # Encode the query to get its embedding
    query_embedding = model.encode([query], device=device)
    
    # Compute cosine similarity between the query and all course embeddings
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    
    # Filter courses by branch if specified
    if branch:
        filtered_courses = [
            (courses[i], similarities[i], years[i], branches[i], categories[i]) 
            for i in range(len(courses)) if branches[i] == branch
        ]
    else:
        filtered_courses = [
            (courses[i], similarities[i], years[i], branches[i], categories[i]) 
            for i in range(len(courses))
        ]
    
    # Sort filtered courses by similarity
    filtered_courses.sort(key=lambda x: x[1], reverse=True)
    
    # Get top_k most similar courses
    top_k_courses = filtered_courses[:top_k]
    
    return top_k_courses

# Example usage
query = "Data Scientist"
branch = "BTech-Computer Engineering"  # Filter by branch (optional)
top_courses = retrieve_courses(query, branch=branch, top_k=20)

print("Top matching courses:")
for course, similarity, year, branch, category in top_courses:
    print(f"Course: {course}, Year: {year}, Branch: {branch}, Category: {category}, Similarity: {similarity:.4f}")
