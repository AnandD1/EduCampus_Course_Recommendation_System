import pandas as pd
import json

# Load CSV file
file_path = r"NPTEL Course List.csv"  # Give path to NPTEL course list
df = pd.read_csv(file_path, encoding='ISO-8859-1')  # Specify the encoding

# Initialize the final JSON structure
output_data = {"UG/PG": {}, "UG": {}, "PG": {}}

# Get unique values in UG/PG column
unique_categories = df["UG/PG"].unique()

# Segregate data
for category in unique_categories:
    filtered_df = df[df["UG/PG"] == category]  # Filter based on UG/PG column
    
    # Store data in structured format with "Course Name" as the key
    category_data = {}
    for _, row in filtered_df.iterrows():
        course_name = row["Course Name"]
        category_data[course_name] = row.drop(labels=["UG/PG", "Course Name"]).to_dict()
    
    output_data[category] = category_data

# Save to JSON file
json_file_path = "output.json"
with open(json_file_path, "w", encoding="utf-8") as json_file:
    json.dump(output_data, json_file, indent=4, ensure_ascii=False)

print(f"JSON file saved as {json_file_path}")