import argparse
from config import Config
from logger_config import setup_logging
from orchestrator import PipelineOrchestrator
from agents.query_agent import QueryAgent

def main():
    # Initialize logging
    setup_logging(Config.LOG_FILE)
    
    parser = argparse.ArgumentParser(description="Modular Agentic RAG System")
    parser.add_argument("command", choices=["pipeline", "query", "test-agent"], help="Action to perform")
    parser.add_argument("--path", help="Path to data directory")
    parser.add_argument("--query", help="Question for the query agent (single question)")
    parser.add_argument("--file", help="Path to a text file containing multiple questions (one per line)")
    parser.add_argument("--provider", choices=["ollama"], help="Provider to use (default: ollama)")
    parser.add_argument("--agent", choices=["connection", "ingestion", "parsing", "preprocessing", "chunking", "metadata", "embedding", "storage"], help="Agent to test (for test-agent command)")
    parser.add_argument("--force", action="store_true", help="Force re-processing of all files")
    parser.add_argument("--payload", help="JSON string or path to JSON file containing enterprise payload")
    parser.add_argument("--tenant", default="default", help="Tenant ID (default: default)")
    parser.add_argument("--collection", default="modular_rag_collection", help="Collection Name (default: modular_rag_collection)")

    args = parser.parse_args()
    
    # Handle Enterprise Payload
    payload_data = None
    if args.payload:
        import json
        import os
        # Normalize path and check existence
        payload_path = os.path.abspath(args.payload)
        if os.path.exists(payload_path) and os.path.isfile(payload_path):
            with open(payload_path, "r") as f:
                payload_data = json.load(f)
        else:
            try:
                payload_data = json.loads(args.payload)
            except json.JSONDecodeError:
                print(f"Error: Could not find file '{args.payload}' and it's not valid JSON.")
                return

    # Initialize and run Connection Agent to verify Vector DB
    from agents.connection_agent import ConnectionAgent
    try:
        conn_agent = ConnectionAgent()
        # If payload provides a different DB, we should ideally check that.
        # For now, generic check.
        print(f"\n[Connection Check] {conn_agent.run()}\n")
    except Exception as e:
        print(f"\n[Connection Check] Warning: Could not verify DB connection: {e}\n")

    # Apply provider override if specified
    if args.provider:
        Config.LLM_PROVIDER = args.provider
        Config.EMBED_PROVIDER = args.provider

    if args.command == "pipeline":
        if not payload_data and not args.path:
            # Interactive mode for better visibility
            print("\n--- Data Ingestion Setup ---")
            print("1. Local Directory")
            print("2. AWS S3 (Config in payload.json)")
            print("3. Google Drive (Config in payload.json)")
            choice = input("\nSelect source type [1-3, default=1]: ") or "1"
            
            if choice == "1":
                # --- PHASE 16: Interactive multi-file upload loop ---
                print("\n" + "="*55)
                print("  📁  FILE UPLOAD — Add files one by one")
                print("="*55)
                print("  Supported: PDF, DOCX, XLSX, PPTX, TXT, CSV, PNG, JPG")
                print("  Enter a file or folder path, then press Enter.")
                print("  When done, just press Enter on an empty line.")
                print("="*55)
                
                collected_paths = []
                while True:
                    idx = len(collected_paths) + 1
                    raw = input(f"  File/Folder #{idx} (or Enter to finish): ")
                    # Robust sanitize: strip whitespace + any leading junk chars like ], [, ", '
                    import re
                    entry = re.sub(r'^[\]\[\'"\s]+', '', raw)  # strip leading junk
                    entry = re.sub(r'[\]\[\'"\s]+$', '', entry)  # strip trailing junk
                    if not entry:
                        if not collected_paths:
                            print("  [!] No files added. Using default 'data' folder.")
                            collected_paths = ["data"]
                        break
                    collected_paths.append(entry)
                    print(f"  ✅ Added: {entry}")
                
                # Join as comma-separated for IngestionAgent batch processing
                path = ", ".join(collected_paths)
                print(f"\n  📦 Total: {len(collected_paths)} file(s)/folder(s) queued for processing.\n")

                print("-"*55)
                print("  🏷️  SETUP — Who are you & where to store?")
                print("-"*55)
                tenant = input(f"  Tenant/User ID [default={args.tenant}]: ") or args.tenant

                print()
                print("  📂  Collection = a logical GROUP name for these files.")
                print("  Examples: 'aadhar_docs', 'sales_2024', 'hari_contracts'")
                print("  ⚠️  Do NOT use a filename here. Use a short project name.")
                collection_input = input(f"  Collection Name [default={args.collection}]: ").strip()
                # Validate: warn if it looks like a filename
                if collection_input and ('.' in collection_input or '\\' in collection_input or '/' in collection_input):
                    print(f"  ⚠️  Warning: '{collection_input}' looks like a filename, not a collection name.")
                    use_anyway = input("  Use it anyway? (y/N): ").strip().lower()
                    if use_anyway != 'y':
                        collection_input = input(f"  Enter a simple Collection Name (e.g. 'my_docs'): ").strip()
                collection = collection_input or args.collection


                from models import RequestPayload
                default_payload = {
                    "tenant_id": tenant,
                    "user_id": "admin",
                    "subscription_tier": "enterprise",
                    "initial_payload": {
                        "input_dir": path,
                        "collection_name": collection,
                        "source_type": "local",
                        "force": args.force
                    }
                }
                PipelineOrchestrator().run_pipeline(default_payload)
                # --- REMIND USER HOW TO QUERY THIS COLLECTION ---
                print("\n" + "="*55)
                print(f"  ✅ Pipeline complete! Ingestion done.")
                print(f"  📂  Collection used: '{collection}'")
                print(f"  🔍  To query this data, run:")
                print(f"      python main.py query --collection {collection} --query \"your question\"")
                print("="*55 + "\n")
            elif choice == "2":
                # AWS S3 Interactive
                print("\n[bold cyan]--- AWS S3 Ingestion Setup ---[/bold cyan]")
                bucket = input("Enter S3 Bucket Name: ")
                prefix = input("Enter S3 Prefix/Folder (optional): ") or ""
                tenant = input(f"Enter Tenant ID [default={args.tenant}]: ") or args.tenant
                collection = input(f"Enter Collection Name [default={args.collection}]: ") or args.collection

                default_payload = {
                    "tenant_id": tenant,
                    "user_id": "admin",
                    "subscription_tier": "enterprise",
                    "initial_payload": {
                        "s3_bucket": bucket,
                        "s3_prefix": prefix,
                        "collection_name": collection,
                        "source_type": "s3",
                        "force": args.force
                    }
                }
                PipelineOrchestrator().run_pipeline(default_payload)
            elif choice == "3":
                # Google Drive Interactive
                print("\n[bold green]--- Google Drive Ingestion Setup ---[/bold green]")
                folder_id = input("Enter Google Drive Folder ID: ")
                tenant = input(f"Enter Tenant ID [default={args.tenant}]: ") or args.tenant
                collection = input(f"Enter Collection Name [default={args.collection}]: ") or args.collection

                default_payload = {
                    "tenant_id": tenant,
                    "user_id": "admin",
                    "subscription_tier": "enterprise",
                    "initial_payload": {
                        "folder_id": folder_id,
                        "collection_name": collection,
                        "source_type": "google_drive",
                        "force": args.force
                    }
                }
                PipelineOrchestrator().run_pipeline(default_payload)
        elif payload_data:
            PipelineOrchestrator().run_pipeline(payload_data)
        else:
            # Standard CLI path
            from models import RequestPayload
            default_payload = {
                "tenant_id": args.tenant,
                "user_id": "admin",
                "subscription_tier": "free",
                "initial_payload": {
                    "input_dir": args.path,
                    "collection_name": args.collection,
                    "force": args.force
                }
            }
            PipelineOrchestrator().run_pipeline(default_payload)
    elif args.command == "query":
        # Apply Global Config before creating Agent
        Config.CURRENT_TENANT = args.tenant
        Config.CURRENT_COLLECTION = args.collection
        
        agent = QueryAgent(collection_name=args.collection)
        
        # If payload has a query, use it
        query_text = args.query
        if payload_data and "initial_payload" in payload_data:
            query_text = payload_data["initial_payload"].get("query", query_text)
            # Re-apply tenant/collection if present in payload
            if "tenant_id" in payload_data:
                Config.CURRENT_TENANT = payload_data["tenant_id"]
            if "collection_name" in payload_data["initial_payload"]:
                Config.CURRENT_COLLECTION = payload_data["initial_payload"]["collection_name"]
                agent = QueryAgent(collection_name=Config.CURRENT_COLLECTION)

        if args.file:
            # Batch mode from file
            try:
                with open(args.file, "r", encoding="utf-8") as f:
                    questions = [line.strip() for line in f if line.strip()]
                
                print(f"\nProcessing {len(questions)} questions from {args.file}...\n")
                for i, q in enumerate(questions, 1):
                    print(f"--- Q{i}: {q} ---")
                    answer = agent.run(q)
                    print(f"AI: {answer}\n")
                    
            except Exception as e:
                print(f"Error reading question file: {e}")
                
        elif query_text:
            # Single query mode
            result = agent.run(query_text)
            
            # --- BEAUTIFUL PRESENTATION (PHASE 12 + 16) ---
            from rich.console import Console
            from rich.panel import Panel
            from rich.markdown import Markdown
            from rich.table import Table
            from rich import box
            
            console = Console()
            
            if isinstance(result, dict) and "answer" in result:
                # 1. Main Answer Panel
                answer_md = Markdown(result['answer'])
                console.print(Panel(answer_md, title="[bold green]One Global Intelligence Response[/bold green]", border_style="green", expand=False))
                
                # 2. Research Metadata Table
                table = Table(show_header=True, header_style="bold cyan", box=box.ROUNDED)
                table.add_column("Research Metric", style="dim")
                table.add_column("Details")
                table.add_row("Sources Found", ", ".join(result.get('sources', ['None'])))
                table.add_row("Context Depth", f"{result.get('context_used', 'N/A')} chunks analyzed")
                table.add_row("Report Format", result.get('report_format', 'all').upper())
                console.print(table)

                # 3. Download Links Block
                download_links = result.get("download_links", {})
                if download_links:
                    link_table = Table(show_header=True, header_style="bold yellow", box=box.SIMPLE, title="📄 Report Download Links")
                    link_table.add_column("Format", style="bold")
                    link_table.add_column("Path / URL")
                    for fmt_key, link in download_links.items():
                        link_table.add_row(fmt_key.upper(), link)
                    console.print(link_table)
            else:
                console.print(f"\n[bold red]Result:[/bold red] {result}\n")
        else:
            print("Error: Either --query, --file, or a query in --payload is required.")

    elif args.command == "test-agent":
        if not args.agent:
            print("Error: --agent is required for test-agent command.")
            print("Available agents: connection, ingestion, parsing, preprocessing, chunking, metadata, embedding, storage")
        else:
            # We use the orchestrator to run up to the specific agent
            # This ensures they receive the correct input data from previous steps
            path = args.path if args.path else "data"
            
            # Construct dummy payload for test
            test_payload = payload_data if payload_data else {
                "tenant_id": "test_tenant",
                "user_id": "test_user",
                "subscription_tier": "free",
                "initial_payload": {
                    "input_dir": path,
                    "collection_name": "test_collection",
                    "force": args.force
                }
            }
            
            print(f"Testing pipeline up to agent: {args.agent} (Tenant: {test_payload.get('tenant_id')})")
            PipelineOrchestrator().run_pipeline(test_payload, stop_after=args.agent)

if __name__ == "__main__":
    main()
