from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import json
import google.generativeai as genai
import torch
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

app = Flask(__name__)
CORS(app, resources={
    r"/*": {
        "origins": ["http://localhost:8080", "http://127.0.0.1:8080", "http://localhost:3000", "http://127.0.0.1:3000"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization"],
        "supports_credentials": True
    }
})

# Configure the Gemini model
genai.configure(api_key="****")
generation_config = {
    "temperature": 1,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 8192,
}
model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config=generation_config,
)

# Load work program dictionary
with open(r"data\\work_program_dict.json", "r") as f:
    work_program_dict = json.load(f)

# Initialize FAISS and SentenceTransformer
device = "cuda" if torch.cuda.is_available() else "cpu"
sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(device)

# Load Coursera FAISS index and metadata
coursera_index = faiss.read_index(r'data\faiss_coursera_courses.index')
with open(r'data\faiss_coursera_metadata.json', 'r', encoding='utf-8') as f:
    coursera_course_metadata = json.load(f)
coursera_course_names = list(coursera_course_metadata.keys())

# Load NPTEL FAISS index and metadata
nptel_index = faiss.read_index(r'data\nptel_course_embeddings.index')
with open(r"data\faiss_nptel_course_names.json", "r", encoding="utf-8") as f:
    nptel_course_names = json.load(f)
with open(r"data\nptelCourseList.json", "r", encoding="utf-8") as f:
    nptel_data = json.load(f)

def load_cache():
    try:
        with open('recommendation_cache.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

def save_cache(cache):
    with open('recommendation_cache.json', 'w', encoding='utf-8') as f:
        json.dump(cache, f, indent=4, ensure_ascii=False)

recommendation_cache = load_cache()

def check_cache_similarity(user_message, cache_keys):
    if not cache_keys:
        return None, 0.0
    
    similarity_prompt = (
        f"You are a similarity checker. Compare the following aspiration with existing cached aspirations:\n"
        f"New aspiration: '{user_message}'\n"
        f"Cached aspirations: {cache_keys}\n\n"
        f"Instructions:\n"
        f"1. If the new aspiration is very similar to any cached aspiration, return that aspiration\n"
        f"2. Consider semantic similarity, not just exact matches\n"
        f"3. Return your response in this format: (cached_aspiration, similarity_score)\n"
        f"4. If no similar aspiration found, return: (None, 0.0)\n"
        f"5. Similarity score should be between 0 and 1\n\n"
        f"Response format example:\n"
        f"('machine learning expert', 0.95) or (None, 0.0)\n"
    )
    
    chat_session = model.start_chat(history=[])
    response = chat_session.send_message(similarity_prompt)
    result = eval(response.text.strip())
    return result

def retrieve_coursera_courses(query, top_k=20):
    query_embedding = sentence_model.encode([query], device=device)
    query_embedding = np.array(query_embedding).astype('float32').reshape(1, -1)
    distances, indices = coursera_index.search(query_embedding, top_k)
    return [coursera_course_names[idx] for idx in indices[0]]

def retrieve_nptel_courses(query, top_k=20):
    query_embedding = sentence_model.encode([query], device=device)
    query_embedding = np.array(query_embedding).astype('float32').reshape(1, -1)
    distances, indices = nptel_index.search(query_embedding, top_k)
    results = []
    for idx in indices[0]:
        course_name = nptel_course_names[idx]
        for category in nptel_data:
            if course_name in nptel_data[category]:
                results.append(course_name)
                break
    return results

# ...existing route handlers...
@app.route('/')
def index():
    branches = sorted([branch for branch in work_program_dict.keys() if branch != 'DESH-DESH'])
    # Return the branches as a JSON response
    return jsonify({'branches': branches})

@app.route('/get_years', methods=['POST'])
def get_years():
    branch = request.json.get("branch")
    if branch in work_program_dict:
        years = list(work_program_dict[branch].keys())  # Get year options for the selected branch
        if 'FY' not in years:
            years.append('FY')
        # Define the year order
        year_order = ['FY', 'SY', 'TY', 'BTech']
        # Sort years based on the defined order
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

    cache_keys = list(recommendation_cache.keys())
    similar_aspiration, similarity_score = check_cache_similarity(user_message, cache_keys)

    # If similar aspiration found with high similarity score, use cached results
    if similar_aspiration and similarity_score > 0.85:
        print(f"Using cached results for similar aspiration: {similar_aspiration}")
        return jsonify({'relevant_courses': recommendation_cache[similar_aspiration]})

    # Define year order and populate courses
    year_order = ['FY', 'SY', 'TY', 'BTech']
    courses_by_type = {'CP': {year: [] for year in year_order}, 'EL': {year: [] for year in year_order}}

    # ...existing course population logic...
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

    # Step 1: Get requirements list using Gemini
    initial_prompt = f"User has typed in: '{user_message}'. What are the top 4 requirements (subjects) to achieve this? Provide the answer in a Python list format. Keep the requirements concise, to the point. Avoid sentences. Also, your output should only be the python list, nothing more, nothing less. Start your response with [ and end with ]. Each element in single quotes."
    chat_session = model.start_chat(history=[])
    response = chat_session.send_message(initial_prompt)
    requirements_list = eval(response.text.strip())
    print("Requirements List:", requirements_list)

    # Step 2: Find relevant courses for CP and EL using Gemini
    relevant_courses = {'CP': {}, 'EL': {}, 'Coursera': {}, 'NPTEL': {}}
    for category in ['CP', 'EL']:
        relevant_courses[category] = {}
        for year in year_order:
            course_prompt = (
                f"You are a course recommendation system. Your task is to analyze the following:\n"
                f"Available courses: {courses_by_type[category][year]}\n"
                f"Requirements: {requirements_list}\n\n"
                f"Instructions:\n"
                f"1. Select ONLY courses from the available courses list\n"
                f"2. Choose maximum 4 most relevant courses that match the requirements\n"
                f"3. If no relevant courses found, return an empty list: []\n"
                f"4. Format your response EXACTLY as a Python list with string elements\n"
                f"5. DO NOT include any explanations or additional text\n"
                f"6. DO NOT include empty strings or quotes\n\n"
                f"Expected format examples:\n"
                f"['Database Systems', 'Data Structures', 'Algorithms']\n"
                f"['Machine Learning']\n"
                f"[]\n\n"
                f"Provide your response:"
            )
            response = chat_session.send_message(course_prompt)
            response_text = response.text.strip()
            if response_text.startswith('[') and response_text.endswith(']'):
                response_text = response_text[1:-1]
            # print("Response:", response_text)
            courses_list = eval(f"[{response_text}]")
            courses_list = [course.title() for course in courses_list]
            relevant_courses[category][year] = courses_list

    # Step 3: Find relevant Coursera courses using FAISS
    coursera_intermediate_results = []
    for requirement in requirements_list:
        coursera_intermediate_results.extend(retrieve_coursera_courses(requirement, top_k=20))

    coursera_prompt = (
        f"You are a course recommendation system. Your task is to analyze the following:\n"
        f"Available courses: {coursera_intermediate_results}\n"
        f"User aspiration: {user_message}\n\n"
        f"Instructions:\n"
        f"1. Select ONLY courses from the available courses list\n"
        f"2. Choose maximum 4 most relevant courses that match the user aspiration\n"
        f"3. Ignore courses in foreign languages unless specifically requested\n"
        f"4. Format your response EXACTLY as a Python list with string elements\n"
        f"5. DO NOT include any explanations or additional text\n"
        f"6. DO NOT include empty strings, duplicates, or quotes\n"
        f"7. If no relevant courses found, return an empty list: []\n\n"
        f"Expected format examples:\n"
        f"['Machine Learning A-Z', 'Python for Data Science', 'Deep Learning Specialization']\n"
        f"['Web Development Bootcamp']\n"
        f"[]\n\n"
        f"Provide your response:"
    )
    response = chat_session.send_message(coursera_prompt)
    response_text = response.text.strip()
    courses_list = eval(response_text)
    relevant_courses['Coursera'] = [course.title() for course in courses_list]

    # Step 4: Find relevant NPTEL courses using FAISS
    nptel_intermediate_results = []
    for requirement in requirements_list:
        nptel_intermediate_results.extend(retrieve_nptel_courses(requirement, top_k=20))

    nptel_prompt = (
        f"You are a course recommendation system. Your task is to analyze the following:\n"
        f"Available courses: {nptel_intermediate_results}\n"
        f"User aspiration: {user_message}\n\n"
        f"Instructions:\n"
        f"1. Select ONLY courses from the available courses list\n"
        f"2. Choose maximum 4 most relevant courses that match the user aspiration\n"
        f"3. Ignore courses in foreign languages unless specifically requested\n"
        f"4. Format your response EXACTLY as a Python list with string elements\n"
        f"5. DO NOT include any explanations or additional text\n"
        f"6. DO NOT include empty strings, duplicates, or quotes\n"
        f"7. If no relevant courses found, return an empty list: []\n\n"
        f"Expected format examples:\n"
        f"['Engineering Mathematics', 'Introduction to Machine Learning', 'Data Science Fundamentals']\n"
        f"['Advanced Python Programming']\n"
        f"[]\n\n"
        f"Provide your response:"
    )
    response = chat_session.send_message(nptel_prompt)
    response_text = response.text.strip()
    courses_list = eval(response_text)
    relevant_courses['NPTEL'] = [course.title() for course in courses_list]

    recommendation_cache[user_message] = relevant_courses
    save_cache(recommendation_cache)

    return jsonify({'relevant_courses': relevant_courses})

if __name__ == '__main__':
    app.run(debug=True, port=5001)