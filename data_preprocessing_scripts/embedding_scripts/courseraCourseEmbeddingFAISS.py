import json
import torch
import faiss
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

# Convert embeddings to float32 numpy array for FAISS
embeddings_np = np.array(embeddings).astype('float32')

# Initialize FAISS index
dimension = embeddings_np.shape[1]  # The dimensionality of the embeddings
index = faiss.IndexFlatL2(dimension)  # Using L2 (Euclidean) distance for similarity search

# Add embeddings to FAISS index
index.add(embeddings_np)

# Save the FAISS index
faiss.write_index(index, 'faiss_coursera_courses.index')

# Save course names and links for later reference
course_metadata = {
    course_name: course_data[course_name]["link"] 
    for course_name in course_names
}

with open('faiss_coursera_metadata.json', 'w', encoding='utf-8') as f:
    json.dump(course_metadata, f, ensure_ascii=False, indent=4)

print("FAISS index has been saved to 'faiss_coursera_courses.index'")
print("Course metadata has been saved to 'faiss_coursera_metadata.json'")

# Optional: Test the index
def test_search(query, top_k=5):
    # Generate query embedding
    query_embedding = model.encode([query], device=device)
    query_embedding = np.array(query_embedding).astype('float32').reshape(1, -1)
    
    # Search using FAISS
    distances, indices = index.search(query_embedding, top_k)
    
    print(f"\nTop {top_k} matches for query: '{query}'")
    for idx, (dist, idx_in_array) in enumerate(zip(distances[0], indices[0])):
        course_name = course_names[idx_in_array]
        print(f"{idx+1}. {course_name}")
        print(f"   Link: {course_data[course_name]['link']}")
        print(f"   Distance: {dist:.4f}")

# Test the index with a sample query
test_search("Machine Learning", 5)