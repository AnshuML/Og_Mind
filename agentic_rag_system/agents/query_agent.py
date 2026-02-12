import requests
import chromadb
from tenacity import retry, stop_after_attempt, wait_exponential
from agents.base_agent import BaseAgent
from config import Config
import google.generativeai as genai
from groq import Groq

class QueryAgent(BaseAgent):
    def __init__(self, collection_name="modular_rag_collection"):
        super().__init__("QueryAgent")
        self.auth = (Config.OLLAMA_USERNAME, Config.OLLAMA_PASSWORD)
        self.host = Config.OLLAMA_HOST
        self.client = chromadb.PersistentClient(path=Config.VECTOR_DB_DIR)
        self.collection = self.client.get_or_create_collection(name=collection_name)
        
        if Config.LLM_PROVIDER == "gemini" or Config.EMBED_PROVIDER == "gemini":
            genai.configure(api_key=Config.GOOGLE_API_KEY)
        if Config.LLM_PROVIDER == "groq":
            self.groq_client = Groq(api_key=Config.GROQ_API_KEY)

    def run(self, query: str):
        self.log(f"Processing query: {query} using {Config.LLM_PROVIDER}")
        try:
            # Use Gemini embeddings if provider is gemini OR if we're using Groq (as Groq has no embed API)
            if Config.EMBED_PROVIDER == "gemini" or Config.LLM_PROVIDER == "groq":
                embedding = self._get_gemini_embedding(query)
            else:
                embedding = self._get_ollama_embedding(query)

            if not embedding:
                return "Failed to generate query embedding."
            
            results = self.collection.query(query_embeddings=[embedding], n_results=3)
            context = "\n\n".join(results['documents'][0])
            
            # Use appropriate LLM to generate answer
            if Config.LLM_PROVIDER == "groq":
                answer = self._generate_answer_groq(query, context)
            elif Config.LLM_PROVIDER == "gemini":
                answer = self._generate_answer_gemini(query, context)
            else:
                answer = self._generate_answer_ollama(query, context)
                
            return answer
        except Exception as e:
            return f"Query processing failed: {str(e)}"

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
        return None

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def _get_gemini_embedding(self, text):
        result = genai.embed_content(
            model=Config.GEMINI_EMBED_MODEL,
            content=text,
            task_type="retrieval_query"
        )
        return result.get("embedding", [])

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def _generate_answer_ollama(self, query, context):
        prompt = f"System: Answer the question strictly using only the provided context. If the answer is not in the context, say you don't know.\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        payload = {"model": Config.OLLAMA_LLM_MODEL, "prompt": prompt, "stream": False}
        res = requests.post(
            f"{self.host}/api/generate", 
            json=payload, 
            auth=self.auth, 
            verify=False,
            timeout=Config.REQUEST_TIMEOUT
        )
        if res.status_code == 200:
            return res.json().get("response", "Error generating answer.")
        return "Error from Ollama server."

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def _generate_answer_groq(self, query, context):
        prompt = f"Answer the question strictly using only the provided context. If the answer is not in the context, say you don't know.\n\nContext:\n{context}\n\nQuestion: {query}"
        chat_completion = self.groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=Config.GROQ_LLM_MODEL,
        )
        return chat_completion.choices[0].message.content

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def _generate_answer_gemini(self, query, context):
        prompt = f"Answer the question strictly using only the provided context. If the answer is not in the context, say you don't know.\n\nContext:\n{context}\n\nQuestion: {query}"
        model = genai.GenerativeModel(Config.GEMINI_LLM_MODEL)
        response = model.generate_content(prompt)
        return response.text
