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

    def run_pipeline(self, payload_input, stop_after: str = None):
        if isinstance(payload_input, dict):
            from models import RequestPayload
            payload = RequestPayload.from_dict(payload_input)
        else:
            payload = payload_input
            
        # Apply enterprise config
        from config import Config
        Config.apply_payload(payload)
        
        input_dir = payload.initial_payload.input_dir
        force = payload.initial_payload.force
        
        print(f"\n--- Starting Modular RAG Pipeline [Tenant: {payload.tenant_id}] (Stop after: {stop_after if stop_after else 'Complete'}) ---\n")
        
        if stop_after == "connection":
            from agents.connection_agent import ConnectionAgent
            res = ConnectionAgent().run()
            print(f"✓ Connection check: {res}")
            print(f"\n[INFO] Pipeline stopped after Connection stage.")
            return res
        
        # 1. Ingestion
        # If stop_after is set, it's a test run. We DON'T want to save the state.
        save_state = True if stop_after is None else False
        
        source_info = payload.initial_payload.source_type if hasattr(payload.initial_payload, 'source_type') else "local"
        print(f"Running IngestionAgent (Source: {source_info})...")
        files = self.ingestion_agent.run(payload.initial_payload, force=force, save_state=save_state)
        
        if not files:
            if stop_after:
                # In test mode, if no NEW files, proceed with all files to allow stage testing
                print("ℹ No new files found. Procedding with all existing files for test purposes...")
                files = self.ingestion_agent._discover_files(input_dir)
            else:
                print("✓ No new or changed files to process. All documents are already up-to-date.")
                print("\n--- Pipeline Finished: Nothing to do. ---\n")
                return []
                
        print(f"✓ Ingestion completed - {len(files)} file(s) available for processing\n")
        if stop_after == "ingestion":
            print(f"\n[INFO] Pipeline stopped after Ingestion stage (Requested via stop_after='ingestion').")
            print(f"--- Found {len(files)} files. ---")
            print(f"To run the full pipeline, use the 'pipeline' command instead of 'test-agent'.\n")
            return files
            
        # 2. Parsing
        print("Running ParsingAgent...")
        parsed = self.parsing_agent.run(files)
        if not parsed: return print("No content parsed.")
        print(f"✓ Parsing successfully completed - Parsed {len(parsed)} documents\n")
        if stop_after == "parsing":
            print(f"\n[INFO] Pipeline stopped after Parsing stage (Requested via stop_after='parsing').")
            print(f"--- Processed {len(parsed)} documents in this stage. ---")
            print(f"To run the full pipeline, use the 'pipeline' command instead of 'test-agent'.\n")
            return parsed

        # 3. Preprocessing
        print("Running PreprocessingAgent...")
        processed = self.preprocessing_agent.run(parsed)
        print(f"✓ Preprocessing successfully completed - Processed {len(processed)} documents\n")
        if stop_after == "preprocessing":
            print(f"\n[INFO] Pipeline stopped after Preprocessing stage (Requested via stop_after='preprocessing').")
            print(f"--- Processed {len(processed)} documents in this stage. ---")
            print(f"To run the full pipeline, use the 'pipeline' command instead of 'test-agent'.\n")
            return processed

        # 4. Chunking
        print("Running ChunkingAgent...")
        chunks = self.chunking_agent.run(processed)
        if not chunks: return print("No chunks created.")
        print(f"✓ Chunking successfully completed - Created {len(chunks)} chunks\n")
        if stop_after == "chunking":
            print(f"\n[INFO] Pipeline stopped after Chunking stage (Requested via stop_after='chunking').")
            print(f"--- Created {len(chunks)} chunks in this stage. ---")
            print(f"To run the full pipeline, use the 'pipeline' command instead of 'test-agent'.\n")
            return chunks

        # 5. Metadata
        print("Running MetadataAgent...")
        enriched = self.metadata_agent.run(chunks)
        print(f"✓ Metadata enrichment successfully completed - Enriched {len(enriched)} chunks\n")
        if stop_after == "metadata":
            print(f"\n[INFO] Pipeline stopped after Metadata stage (Requested via stop_after='metadata').")
            print(f"--- Enriched {len(enriched)} chunks in this stage. ---")
            print(f"To run the full pipeline, use the 'pipeline' command instead of 'test-agent'.\n")
            return enriched

        # 6. Embedding
        print("Running EmbeddingAgent...")
        embeddings = self.embedding_agent.run(enriched)
        if not embeddings: return print("No embeddings generated.")
        print(f"✓ Embedding successfully completed - Generated {len(embeddings)} embeddings\n")
        if stop_after == "embedding":
            print(f"\n[INFO] Pipeline stopped after Embedding stage (Requested via stop_after='embedding').")
            print(f"--- Generated {len(embeddings)} embeddings in this stage. ---")
            print(f"To run the full pipeline, use the 'pipeline' command instead of 'test-agent'.\n")
            return embeddings

        # 7. Storage
        print("Running StorageAgent...")
        result = self.storage_agent.run(embeddings)
        print(f"✓ Storage successfully completed\n")
        if stop_after == "storage":
            print(f"\n[INFO] Pipeline stopped after Storage stage (Requested via stop_after='storage').")
            print(f"--- Successfully stored {len(embeddings)} items. ---")
            print(f"To run the full pipeline, use the 'pipeline' command instead of 'test-agent'.\n")
            return result
            
        print(f"\n--- Pipeline Finished: {result} ---\n")
        return result
