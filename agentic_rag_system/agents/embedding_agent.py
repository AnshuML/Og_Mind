import requests
from tenacity import retry, stop_after_attempt, wait_exponential
from agents.base_agent import BaseAgent
from config import Config
import google.generativeai as genai

class EmbeddingAgent(BaseAgent):
    def __init__(self):
        super().__init__("EmbeddingAgent")
        self.auth = (Config.OLLAMA_USERNAME, Config.OLLAMA_PASSWORD)
        self.host = Config.OLLAMA_HOST
        if Config.EMBED_PROVIDER == "gemini":
            genai.configure(api_key=Config.GOOGLE_API_KEY)

    def run(self, chunks_data: list):
        embeddings_data = []
        self.log(f"Generating embeddings for {len(chunks_data)} chunks using {Config.EMBED_PROVIDER}...")
        for item in chunks_data:
            try:
                if Config.EMBED_PROVIDER == "gemini":
                    embedding = self._get_gemini_embedding(item['chunk'])
                else:
                    embedding = self._get_ollama_embedding(item['chunk'])
                
                if embedding:
                    item['embedding'] = embedding
                    embeddings_data.append(item)
            except Exception as e:
                self.log(f"Failed to generate embedding for a chunk: {str(e)}")
        return embeddings_data

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def _get_ollama_embedding(self, text):
        payload = {"model": Config.OLLAMA_EMBED_MODEL, "prompt": text}
        res = requests.post(
            f"{self.host}/api/embeddings", 
            json=payload, 
            auth=self.auth, 
            verify=False,
            timeout=Config.REQUEST_TIMEOUT
        )
        if res.status_code == 200:
            return res.json().get("embedding", [])
        return []

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def _get_gemini_embedding(self, text):
        result = genai.embed_content(
            model=Config.GEMINI_EMBED_MODEL,
            content=text,
            task_type="retrieval_document"
        )
        return result.get("embedding", [])
