import argparse
from orchestrator import PipelineOrchestrator
from agents.query_agent import QueryAgent

def main():
    parser = argparse.ArgumentParser(description="Modular Agentic RAG System")
    parser.add_argument("command", choices=["pipeline", "query"], help="Action to perform")
    parser.add_argument("--path", help="Path to data directory")
    parser.add_argument("--query", help="Question for the query agent")
    parser.add_argument("--provider", choices=["ollama", "groq", "gemini"], help="Provider to use")

    args = parser.parse_args()

    # Apply provider override if specified
    from config import Config
    if args.provider:
        Config.LLM_PROVIDER = args.provider
        Config.EMBED_PROVIDER = args.provider

    if args.command == "pipeline":
        if not args.path:
            print("Error: --path is required.")
        else:
            PipelineOrchestrator().run_pipeline(args.path)
    elif args.command == "query":
        if not args.query:
            print("Error: --query is required.")
        else:
            print(f"\nAI: {QueryAgent().run(args.query)}\n")

if __name__ == "__main__":
    main()
