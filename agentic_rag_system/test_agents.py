import argparse
import os
import sys

# Add current directory to path so imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agents.ingestion_agent import IngestionAgent
from agents.parsing_agent import ParsingAgent
from agents.metadata_agent import MetadataAgent
from agents.preprocessing_agent import PreprocessingAgent
from agents.chunking_agent import ChunkingAgent
from agents.embedding_agent import EmbeddingAgent
from agents.storage_agent import StorageAgent
from agents.query_agent import QueryAgent
from config import Config

def main():
    parser = argparse.ArgumentParser(description="Individual Agent Tester")
    parser.add_argument("agent", choices=[
        "ingestion", "parsing", "metadata", "preprocessing", "chunking", 
        "embedding", "storage", "query"
    ], help="Agent to test")
    
    # Arguments for different agents
    parser.add_argument("--path", help="Path for ingestion/parsing agent")
    parser.add_argument("--text", help="Sample text for preprocessing/chunking/embedding/query")
    parser.add_argument("--query", help="Query text for query agent")
    parser.add_argument("--provider", choices=["ollama", "groq", "gemini"], help="Provider to use (overrides config)")

    args = parser.parse_args()

    # Apply provider override if specified
    if args.provider:
        Config.LLM_PROVIDER = args.provider
        Config.EMBED_PROVIDER = args.provider

    if args.agent == "ingestion":
        if not args.path: return print("Error: Provide --path")
        results = IngestionAgent().run(args.path)
        print(f"\nDiscovered Files: {results}")

    elif args.agent == "parsing":
        if not args.path: return print("Error: Provide --path (to a single file or directory)")
        # If directory, find first file
        files = [args.path] if os.path.isfile(args.path) else IngestionAgent().run(args.path)
        if not files: return print("No files found.")
        results = ParsingAgent().run([files[0]])
        print(f"\nMetadata: {results[0].get('metadata')}")
        print(f"\nParsed Content Snippet: {str(results[0]['content'])[:500]}...")

    elif args.agent == "metadata":
        if not args.text: args.text = "Sample content for metadata test."
        if not args.path: return print("Error: Provide --path (to a file for stats)")
        sample_input = [{"source": args.path, "content": args.text}]
        results = MetadataAgent().run(sample_input)
        print(f"\nEnriched Metadata: {results[0].get('metadata')}")

    elif args.agent == "preprocessing":
        if not args.text: return print("Error: Provide --text")
        sample_input = [{"source": "test", "content": args.text, "metadata": {}}]
        results = PreprocessingAgent().run(sample_input)
        print(f"\nMetadata: {results[0].get('metadata')}")
        print(f"\nProcessed Text: {results[0]['content']}")

    elif args.agent == "chunking":
        if not args.text: return print("Error: Provide --text")
        sample_input = [{"source": "test", "content": args.text, "metadata": {}}]
        results = ChunkingAgent().run(sample_input)
        print(f"\nCreated {len(results)} chunks.")
        for i, c in enumerate(results):
            print(f"Chunk {i+1}: {c['chunk'][:100]}...")

    elif args.agent == "embedding":
        if not args.text: return print("Error: Provide --text")
        sample_input = [{"source": "test", "chunk": args.text, "metadata": {}}]
        print(f"Starting embedding generation using {Config.EMBED_PROVIDER}...")
        results = EmbeddingAgent().run(sample_input)
        if results:
            print(f"\nGenerated embedding for chunk. Vector size: {len(results[0]['embedding'])}")
        else:
            print("\nFailed to generate embedding.")

    elif args.agent == "storage":
        if not args.text: return print("Error: Provide --text")
        # Determine correct dimension based on provider
        dim = 3072 if Config.EMBED_PROVIDER == "gemini" else 768
        
        # Need dummy embedding for storage test
        sample_input = [{
            "source": "test.txt",
            "chunk": args.text,
            "metadata": {"type": "text"},
            "embedding": [0.1] * dim 
        }]
        result = StorageAgent().run(sample_input)
        print(f"\nStorage Result: {result}")

    elif args.agent == "query":
        q = args.query or args.text
        if not q: return print("Error: Provide --query or --text")
        print(f"Running query using {Config.LLM_PROVIDER}: {q}")
        result = QueryAgent().run(q)
        print(f"\nQuery Result: {result}")

if __name__ == "__main__":
    main()
