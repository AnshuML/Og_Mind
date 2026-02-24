import os
from dotenv import load_dotenv

# Load .env from parent directory
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

class Config:
    # Ollama Settings
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "https://62.150.178.132:11433/").rstrip('/')
    OLLAMA_USERNAME = os.getenv("OLLAMA_USERNAME", "")
    OLLAMA_PASSWORD = os.getenv("OLLAMA_PASSWORD", "")
    OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")
    OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen3:30b-a3b-thinking-2507-q8_0")
    OCR_MODEL = os.getenv("OLLAMA_OCR_MODEL", "qwen3-vl:latest")
    METADATA_MODEL = os.getenv("OLLAMA_METADATA_MODEL", "qwen3:30b-a3b-thinking-2507-q8_0")
    OLLAMA_RETRIES = 5
    
    # Active Provider
    LLM_PROVIDER = "ollama"
    EMBED_PROVIDER = "ollama"
    VISION_PROVIDER = "ollama"
    
    VECTOR_DB_DIR = os.path.join(os.path.dirname(__file__), "vector_db_data")
    REPORTS_DIR = os.path.join(os.path.dirname(__file__), "generated_reports")
    LOG_FILE = os.path.join(os.path.dirname(__file__), "pipeline.log")
    os.makedirs(REPORTS_DIR, exist_ok=True)  # Auto-create reports dir
    
    # AWS S3 Settings (Production Cloud Storage)
    S3_ENABLED = os.getenv("S3_ENABLED", "false").lower() == "true"
    AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY")
    AWS_SECRET_KEY = os.getenv("AWS_SECRET_KEY")
    AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
    S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")
    BASE_URL = os.getenv("BASE_URL", "http://localhost:8000").rstrip('/')
    CHUNK_SIZE = 1500
    CHUNK_OVERLAP = 200
    
    # Enterprise Overrides
    CURRENT_DB_URL = None
    CURRENT_COLLECTION = "modular_rag_collection"
    CURRENT_TENANT = "default"
    
    @classmethod
    def apply_payload(cls, payload):
        """Applies settings from RequestPayload to the global config."""
        cls.CURRENT_DB_URL = payload.initial_payload.db_url
        cls.CURRENT_COLLECTION = payload.initial_payload.collection_name
        cls.CURRENT_TENANT = payload.tenant_id
        # We could also switch LLM models based on subscription_tier here
        if payload.subscription_tier == "enterprise":
            cls.OLLAMA_NUM_CTX = 8192 # Example tier-based logic
    
    # Network settings
    REQUEST_TIMEOUT = 900
    
    # Context Window
    OLLAMA_NUM_CTX = 8192
    
    # Retrieval Settings
    DEFAULT_RETRIEVAL_K = 20
    
    # Generation Temperature (0.1 for high grounding)
    OLLAMA_TEMP = 0.1
