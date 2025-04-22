import pandas as pd
import json

# Load CSV file
file_path = r"Coursera Course List.csv"  # Give path to coursera course list
df = pd.read_csv(file_path, encoding='ISO-8859-1')  # Specify the encoding

# Initialize the final JSON structure
output_data = {}

# Iterate over each row and structure the data
for _, row in df.iterrows():
    course_name = row["course name"]
    output_data[course_name] = {
        "link": row["link"]
    }

# Save to JSON file
json_file_path = "output.json"
with open(json_file_path, "w", encoding="utf-8") as json_file:
    json.dump(output_data, json_file, indent=4, ensure_ascii=False)

print(f"JSON file saved as {json_file_path}")