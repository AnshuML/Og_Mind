from agents.ingestion_agent import IngestionAgent
from agents.parsing_agent import ParsingAgent
from agents.metadata_agent import MetadataAgent
from agents.preprocessing_agent import PreprocessingAgent
from agents.chunking_agent import ChunkingAgent
from agents.embedding_agent import EmbeddingAgent
from agents.storage_agent import StorageAgent

class PipelineOrchestrator:
    def __init__(self):
        self.ingestion_agent = IngestionAgent()
        self.parsing_agent = ParsingAgent()
        self.metadata_agent = MetadataAgent()
        self.preprocessing_agent = PreprocessingAgent()
        self.chunking_agent = ChunkingAgent()
        self.embedding_agent = EmbeddingAgent()
        self.storage_agent = StorageAgent()

    def run_pipeline(self, input_dir: str):
        print("\n--- Starting Modular RAG Pipeline ---\n")
        
        files = self.ingestion_agent.run(input_dir)
        if not files: return print("No files discovered.")
            
        parsed = self.parsing_agent.run(files)
        if not parsed: return print("No content parsed.")

        # Enrich with specialized metadata agent
        enriched = self.metadata_agent.run(parsed)

        processed = self.preprocessing_agent.run(enriched)
        chunks = self.chunking_agent.run(processed)
        if not chunks: return print("No chunks created.")

        embeddings = self.embedding_agent.run(chunks)
        if not embeddings: return print("No embeddings generated.")

        result = self.storage_agent.run(embeddings)
        print(f"\n--- Pipeline Finished: {result} ---\n")
