import json
import torch
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

# Load SentenceTransformer model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)

# Load the saved FAISS index
index = faiss.read_index('nptel_course_embeddings.index')

# Load course names
with open("faiss_nptel_course_names.json", "r", encoding="utf-8") as f:
    course_names = json.load(f)

# Load original NPTEL data for additional course information
with open(r"data\nptelCourseList.json", "r", encoding="utf-8") as f:
    nptel_data = json.load(f)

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
        
        # Find course details in nptel_data
        course_info = None
        for category in nptel_data:
            if course_name in nptel_data[category]:
                course_info = nptel_data[category][course_name]
                break
        
        if course_info:
            results.append({
                'course': course_name,
                'similarity': 1 / (1 + float(dist)),  # Convert distance to similarity score
                'discipline': course_info.get('Discipline', ''),
                'duration': course_info.get('Duration', ''),
                'link': course_info.get('Click here to Join the course', ''),
                'course_id': course_info.get('Current course ID', '')
            })
    
    return results

# Example usage
query = "Data Scientist"
top_courses = retrieve_courses(query, top_k=20)

print("Top matching courses:")
for result in top_courses:
    print(f"Course: {result['course']}")
    print(f"  Discipline: {result['discipline']}")
    print(f"  Duration: {result['duration']}")
    print(f"  Link: {result['link']}")
    print(f"  Course ID: {result['course_id']}")
    print(f"  Similarity: {result['similarity']:.4f}")
    print()