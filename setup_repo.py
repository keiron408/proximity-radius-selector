import os
import json

# Define root directory (current folder)
ROOT_DIR = os.getcwd()

# Define file names
files = [
    "job_creator_cloud.py",
    "precomputed_nested.parquet",
    "LocalTermites_template.docx",
    "requirements.txt",
]

# Create each file if it doesn't exist
for filename in files:
    path = os.path.join(ROOT_DIR, filename)
    if not os.path.exists(path):
        # Create empty binary file for .parquet and .docx
        if filename.endswith((".parquet", ".docx")):
            with open(path, "wb") as f:
                f.write(b"")  # placeholder binary
        # Create placeholder JSON config
        elif filename == "email_config.json":
            with open(path, "w") as f:
                json.dump({"smtp_server": "", "port": "", "username": "", "password": ""}, f, indent=2)
        # Create empty text/code files
        else:
            with open(path, "w") as f:
                f.write("# Placeholder for {}\n".format(filename))

print("✅ Repo structure created successfully.")