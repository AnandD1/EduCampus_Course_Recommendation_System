import json
import torch
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

# Load the NPTEL course data
with open(r'data\nptelCourseList.json', 'r', encoding='utf-8') as f:
    nptel_data = json.load(f)

# Load SentenceTransformer model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)

def generate_embeddings(nptel_data):
    embeddings_data = []
    course_names = []
    
    # Iterate over UG/PG and other course categories
    for category in nptel_data:
        for course_name, course_info in nptel_data[category].items():
            course_description = course_info.get('Discipline', '') + " " + course_info.get('Duration', '')
            # Generate the embedding for the course description
            embedding = model.encode([course_description], device=device)[0]
            embeddings_data.append(embedding)
            course_names.append(course_name)
    
    return np.array(embeddings_data).astype('float32'), course_names

# Generate embeddings
embeddings_data, course_names = generate_embeddings(nptel_data)

# Initialize FAISS index
dimension = embeddings_data.shape[1]  # The dimensionality of the embeddings
index = faiss.IndexFlatL2(dimension)  # Using L2 (Euclidean) distance for similarity search

# Add embeddings to FAISS index
index.add(embeddings_data)

# Save the FAISS index
faiss.write_index(index, 'nptel_course_embeddings.index')

# Save the course names for later reference
with open('faiss_nptel_course_names.json', 'w', encoding='utf-8') as f:
    json.dump(course_names, f, ensure_ascii=False, indent=4)

print("FAISS index has been saved to 'nptel_course_embeddings.index'")
print("Course names have been saved to 'faiss_nptel_course_names.json'")

# Optional: Test the index
def test_search(query, top_k=5):
    # Generate query embedding
    query_embedding = model.encode([query], device=device)
    query_embedding = np.array(query_embedding).astype('float32').reshape(1, -1)
    
    # Search using FAISS
    distances, indices = index.search(query_embedding, top_k)
    
    print(f"\nTop {top_k} matches for query: '{query}'")
    for idx, (dist, idx_in_array) in enumerate(zip(distances[0], indices[0])):
        print(f"{idx+1}. {course_names[idx_in_array]} (distance: {dist:.4f})")

# Test the index with a sample query
test_search("Machine Learning", 20)