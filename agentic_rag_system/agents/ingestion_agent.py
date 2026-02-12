import os
from agents.base_agent import BaseAgent

class IngestionAgent(BaseAgent):
    def __init__(self):
        super().__init__("IngestionAgent")
        self.supported_extensions = {
            ".pdf", ".docx", ".doc", ".txt", ".csv", ".xlsx", ".xls", 
            ".pptx", ".ppt", ".jpg", ".jpeg", ".png", ".json", ".md", ".html"
        }

    def run(self, input_dir: str):
        self.log(f"Scanning directory: {input_dir}")
        if not os.path.exists(input_dir):
            self.log(f"Error: Directory {input_dir} does not exist.")
            return []

        discovered_files = []
        for root, _, files in os.walk(input_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in self.supported_extensions or ext:
                    full_path = os.path.join(root, file)
                    discovered_files.append(full_path)
        
        self.log(f"Total files found: {len(discovered_files)}")
        return discovered_files
