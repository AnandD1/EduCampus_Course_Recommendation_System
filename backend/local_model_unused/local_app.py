from flask import Flask, render_template, request, jsonify
from flask_cors import CORS  # Import the CORS module
import json
import requests
import re
import json
import torch
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

app = Flask(__name__)

# Enable CORS for all routes
CORS(app)

# Load the JSON file
with open("work_program_dict.json", "r") as f:
    work_program_dict = json.load(f)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)

# Load the saved FAISS index
coursera_index = faiss.read_index(r'faiss_coursera_courses.index')

# Load course metadata
with open(r'faiss_coursera_metadata.json', 'r', encoding='utf-8') as f:
    coursera_course_metadata = json.load(f)

# Get list of course names for index mapping
course_names = list(coursera_course_metadata.keys())

def retrieve_coursera_courses(query, top_k=20):
    # Generate query embedding
    query_embedding = model.encode([query], device=device)
    query_embedding = np.array(query_embedding).astype('float32').reshape(1, -1)
    
    # Search using FAISS
    distances, indices = coursera_index.search(query_embedding, top_k)
    
    # Create list of course information
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        course_name = course_names[idx]
        results.append(course_name)
    
    return results

# Load the saved FAISS index
nptel_index = faiss.read_index(r'nptel_course_embeddings.index')

# Load course names
with open(r"faiss_nptel_course_names.json", "r", encoding="utf-8") as f:
    nptel_course_names = json.load(f)

# Load original NPTEL data for additional course information
with open(r"nptelCourseList.json", "r", encoding="utf-8") as f:
    nptel_data = json.load(f)

def retrieve_nptel_courses(query, top_k=20):
    # Generate query embedding
    query_embedding = model.encode([query], device=device)
    query_embedding = np.array(query_embedding).astype('float32').reshape(1, -1)
    
    # Search using FAISS
    distances, indices = nptel_index.search(query_embedding, top_k)
    
    # Create list of course information
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        course_name = nptel_course_names[idx]
        
        # Find course details in nptel_data
        course_info = None
        for category in nptel_data:
            if course_name in nptel_data[category]:
                course_info = nptel_data[category][course_name]
                break
        
        if course_info:
            results.append(course_name)
    
    return results

# Define the local LLM API call for course generation
def generate_response(prompt):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "deepseek-r1:8b",  # Update this with the correct model name if necessary
        "prompt": prompt
    }
    headers = {
        "Content-Type": "application/json"
    }

    # Send the request to the local LLM API
    response = requests.post(url, data=json.dumps(payload), headers=headers)
    
    # Check if the response is valid
    if response.status_code == 200:
        # Parse and return each line of the response as JSON
        # return [json.loads(line) for line in response.text.splitlines()]
        # Initialize an empty string to accumulate responses
        full_response = ""

        # Process streamed JSON objects
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if "response" in data:
                    full_response += data["response"]

        # Remove <think>...</think> block and newlines below it
        cleaned_response = re.sub(r"<think>.*?</think>\s*\n*", "", full_response, flags=re.DOTALL)
    else:
        return None  # Handle errors gracefully

@app.route('/')
def index():
    branches = sorted([branch for branch in work_program_dict.keys() if branch != 'DESH-DESH'])
    return jsonify({'branches': branches})

@app.route('/get_years', methods=['POST'])
def get_years():
    branch = request.json.get("branch")
    if branch in work_program_dict:
        years = list(work_program_dict[branch].keys())  # Get year options for the selected branch
        if 'FY' not in years:
            years.append('FY')
        year_order = ['FY', 'SY', 'TY', 'BTech']
        sorted_years = [year for year in year_order if year in years]
        return jsonify(sorted_years)
    return jsonify([])

@app.route('/get_response', methods=['POST'])
def get_response():
    data = request.json
    branch = data.get('branch')
    selectedYear = data.get('year')
    user_message = data.get('message')

    if not user_message:
        return jsonify({'error': 'Message is required'}), 400

    # Define the year order and courses
    year_order = ['FY', 'SY', 'TY', 'BTech']
    courses_by_type = {'CP': {year: [] for year in year_order}, 'EL': {year: [] for year in year_order}}

    # Populate the courses_by_type dictionary
    if branch in work_program_dict and not branch.startswith('M'):
        for year, data in work_program_dict["DESH-DESH"].items():
            if year in year_order:
                courses_by_type['CP'][year] = data.get('CP', [])
                if year_order.index(year) >= year_order.index(selectedYear):
                    courses_by_type['EL'][year] = data.get('EL', [])
                else:
                    courses_by_type['EL'][year] = []
        for year, data in work_program_dict[branch].items():
            if year in year_order:
                courses_by_type['CP'][year] = data.get('CP', [])
                if year_order.index(year) >= year_order.index(selectedYear):
                    courses_by_type['EL'][year] = data.get('EL', [])
                else:
                    courses_by_type['EL'][year] = []
    elif branch in work_program_dict and branch.startswith('M'):
        for year, data in work_program_dict[branch].items():
            if year in year_order:
                courses_by_type['CP'][year] = data.get('CP', [])
                if year_order.index(year) >= year_order.index(selectedYear):
                    courses_by_type['EL'][year] = data.get('EL', [])
                else:
                    courses_by_type['EL'][year] = []

    # Step 1: Send the prompt to the local LLM API to get the requirements list
    initial_prompt = f"User has typed in: '{user_message}'. What are the top 4 requirements (subjects) to achieve this? Provide the answer in a Python list format. Keep the requirements concise, to the point. Avoid sentences. Also, your output should only be the python list, nothing more, nothing less. Start your response with [ and end with ]. Each element in single quotes."
    
    # Generate the response using the local API
    requirements_list = generate_response(initial_prompt)
    if not requirements_list:
        return jsonify({'error': 'Failed to generate response from LLM API'}), 500

    print("Requirements List:", requirements_list)

    # Step 2: Find relevant courses for CP and EL
    relevant_courses = {'CP': {}, 'EL': {}, 'Coursera': {}}
    for category in ['CP', 'EL']:
        for year in year_order:
            course_prompt = (
                f"Given the following list of courses: {courses_by_type[category][year]}, "
                f"and the requirements: {requirements_list}, provide a list of relevant courses "
                f"for each requirement from the provided course list only. "
                f"Nothing out of this course list. Be very strict with your course choices. "
                f"Only up to four very relevant courses from the list. Return the answer in list format. "
                f"Final response should start with [ and end with ]. Each element in single quotes. No nested brackets."
            )
            course_response = generate_response(course_prompt)
            relevant_courses[category][year] = course_response if course_response else []
            print(f"Relevant {category} Courses for {year}:", relevant_courses[category][year])

    # Step 3: Find relevant Coursera courses
    coursera_intermediate_results = []

    for requirement in requirements_list:
        coursera_intermediate_results.extend(retrieve_coursera_courses(requirement, top_k=5))

    coursera_prompt = (
        f"Given the following list of courses: {coursera_intermediate_results}, "
        f"and the user aspiration: {user_message}, provide a list of relevant courses "
        f"for the aspiration from the provided course list only. "
        f"Nothing out of this course list. Be very strict with your course choices. "
        "Do not pick courses of other languages unless explicitly mentioned in aspiration. "
        f"Only up to four very relevant courses from the list. No duplicates. Return the answer in list format."
        f"Response should be in the format: ['Course 1', 'Course 2', 'Course 3', 'Course 4']"
    )
    coursera_response = generate_response(coursera_prompt)
    relevant_courses['Coursera'] = coursera_response if coursera_response else []
    print("Relevant Coursera Courses:", relevant_courses['Coursera'])

    # Step 4: Find relevant NPTEL courses
    nptel_intermediate_results = []

    for requirement in requirements_list:
        nptel_intermediate_results.extend(retrieve_nptel_courses(requirement, top_k=5))

    nptel_prompt = (
        f"Given the following list of courses: {nptel_intermediate_results}, "
        f"and the user aspiration: {user_message}, provide a list of relevant courses "
        f"for the aspiration from the provided course list only. "
        f"Nothing out of this course list. Be very strict with your course choices. "
        f"Do not pick courses of other languages unless explicitly mentioned in aspiration. "
        f"Only up to four very relevant courses from the list. No duplicates. Return the answer in list format."
        f"Response should be in the format: ['Course 1', 'Course 2', 'Course 3', 'Course 4']"
    )
    nptel_response = generate_response(nptel_prompt)
    relevant_courses['NPTEL'] = nptel_response if nptel_response else []
    print("Relevant NPTEL Courses:", relevant_courses['NPTEL'])

    # Return the relevant courses as a JSON response
    return jsonify({'relevant_courses': relevant_courses})

if __name__ == '__main__':
    app.run(debug=True, port=5001)
