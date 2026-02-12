import os
import base64
import requests
import PyPDF2
import csv
from tenacity import retry, stop_after_attempt, wait_exponential
from agents.base_agent import BaseAgent
from config import Config

class ParsingAgent(BaseAgent):
    def __init__(self):
        super().__init__("ParsingAgent")
        self.auth = (Config.OLLAMA_USERNAME, Config.OLLAMA_PASSWORD)
        self.host = Config.OLLAMA_HOST

    def run(self, file_paths: list):
        parsed_data = []
        for file_path in file_paths:
            self.log(f"Parsing file: {file_path}")
            ext = os.path.splitext(file_path)[1].lower()
            content = ""

            try:
                if ext == ".pdf": content = self._parse_pdf(file_path)
                elif ext in [".txt", ".md", ".json", ".html"]: content = self._parse_text(file_path)
                elif ext == ".csv": content = self._parse_csv(file_path)
                elif ext in [".xlsx", ".xls"]: content = self._parse_excel(file_path)
                elif ext in [".pptx", ".ppt"]: content = self._parse_pptx(file_path)
                elif ext in [".jpg", ".jpeg", ".png"]: content = self._parse_image(file_path)
                elif ext in [".docx", ".doc"]: content = self._parse_docx(file_path)
                else: content = self._parse_text(file_path)

                if content:
                    parsed_data.append({"source": file_path, "content": content})
            except Exception as e:
                self.log(f"Error parsing {file_path}: {str(e)}")

        return parsed_data

    def _parse_pdf(self, path):
        text = ""
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages: text += (page.extract_text() or "") + "\n"
        return text

    def _parse_text(self, path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f: return f.read()

    def _parse_csv(self, path):
        text = ""
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader: text += " ".join(row) + "\n"
        return text

    def _parse_excel(self, path):
        try:
            import pandas as pd
            df = pd.read_excel(path)
            return df.to_string()
        except: return ""

    def _parse_pptx(self, path):
        try:
            from pptx import Presentation
            prs = Presentation(path)
            text = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"): text.append(shape.text)
            return "\n".join(text)
        except: return ""

    def _parse_docx(self, path):
        try:
            import docx
            doc = docx.Document(path)
            return "\n".join([p.text for p in doc.paragraphs])
        except: return ""

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def _parse_image(self, path):
        with open(path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode('utf-8')
        payload = {"model": Config.OCR_MODEL, "prompt": "Extract text.", "stream": False, "images": [encoded]}
        res = requests.post(
            f"{self.host}/api/generate", 
            json=payload, 
            auth=self.auth, 
            verify=False,
            timeout=Config.REQUEST_TIMEOUT
        )
        return res.json().get("response", "") if res.status_code == 200 else ""
