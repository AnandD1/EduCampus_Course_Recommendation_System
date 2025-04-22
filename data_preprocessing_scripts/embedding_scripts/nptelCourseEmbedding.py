import json
import torch
from sentence_transformers import SentenceTransformer
import numpy as np

# Load the NPTEL course data
with open(r'data\nptelCourseList.json', 'r', encoding='utf-8') as f:
    nptel_data = json.load(f)

# Load SentenceTransformer model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)

# Function to generate embeddings for NPTEL courses
def generate_embeddings(nptel_data):
    embeddings_data = []
    
    # Iterate over UG/PG and other course categories
    for category in nptel_data:
        for course_name, course_info in nptel_data[category].items():
            course_description = course_info.get('Discipline', '') + " " + course_info.get('Duration', '')
            # Generate the embedding for the course description
            embedding = model.encode([course_description], device=device)
            embeddings_data.append({
                'course': course_name,
                'embedding': embedding[0].tolist(),
                'discipline': course_info.get('Discipline', ''),
                'duration': course_info.get('Duration', ''),
                'link': course_info.get('Click here to join the course', ''),
                'course_id': course_info.get('Current Course ID', '')
            })
    
    return embeddings_data

# Generate embeddings
embeddings_data = generate_embeddings(nptel_data)

# Save the embeddings to a JSON file
with open('nptel_course_embeddings.json', 'w', encoding='utf-8') as f:
    json.dump(embeddings_data, f, ensure_ascii=False, indent=4)

print("Embeddings have been saved to 'nptel_course_embeddings.json'.")
