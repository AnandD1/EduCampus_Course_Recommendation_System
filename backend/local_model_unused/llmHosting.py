import requests
import json
import re

url = "http://localhost:11434/api/generate"
payload = {
    "model": "deepseek-r1:8b",
    "prompt": "recommend me 5 Coursera courses for data science. Your response should start with [, end with ], and have the courses in between separated by commas.There should be no additional content other than this."
}
headers = {
    "Content-Type": "application/json"
}

response = requests.post(url, data=json.dumps(payload), headers=headers, stream=True)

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

# Print the final cleaned response
print(cleaned_response)
