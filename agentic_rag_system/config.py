import os
from dotenv import load_dotenv

# Load .env from parent directory
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

class Config:
    # Ollama Settings
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "https://gpu1.oginnovation.com:11433/").rstrip('/')
    OLLAMA_USERNAME = os.getenv("OLLAMA_USERNAME", "anshu")
    OLLAMA_PASSWORD = os.getenv("OLLAMA_PASSWORD", "ka.mle@isys969")
    OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")
    OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")

    # Groq Settings
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_LLM_MODEL = "llama-3.3-70b-versatile"

    # Gemini Settings
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    GEMINI_LLM_MODEL = "models/gemini-2.0-flash"
    GEMINI_EMBED_MODEL = "models/gemini-embedding-001"

    # Active Provider: "ollama", "groq", or "gemini"
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
    EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama")
    
    VECTOR_DB_DIR = os.path.join(os.path.dirname(__file__), "vector_db_data")
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Network settings
    REQUEST_TIMEOUT = 180
