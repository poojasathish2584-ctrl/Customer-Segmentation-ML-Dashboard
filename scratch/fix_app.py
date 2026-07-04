import os

app_path = "Customer-Segmentation/app.py"
if os.path.exists(app_path):
    with open(app_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    modified_content = content.replace("unsafe_style_html", "unsafe_allow_html")
    
    with open(app_path, "w", encoding="utf-8") as f:
        f.write(modified_content)
        
    print("Successfully replaced all occurrences of 'unsafe_style_html' with 'unsafe_allow_html'.")
else:
    print(f"Error: {app_path} not found.")
