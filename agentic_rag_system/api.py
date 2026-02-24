from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, Dict, Any
import uuid
import os

from orchestrator import PipelineOrchestrator
from agents.query_agent import QueryAgent
from agents.export_agent import ExportAgent
from models import RequestPayload
from config import Config

app = FastAPI(title="Modular Agentic RAG API")

# Mount the reports directory to serve files
if not os.path.exists(Config.REPORTS_DIR):
    os.makedirs(Config.REPORTS_DIR)
app.mount("/reports", StaticFiles(directory=Config.REPORTS_DIR), name="reports")

# Simple in-memory task tracker
ingestion_tasks = {}

@app.post("/ingest")
async def ingest_data(payload: Dict[str, Any], background_tasks: BackgroundTasks):
    try:
        # Validate payload using our model
        request_data = RequestPayload.from_dict(payload)
        task_id = str(uuid.uuid4())
        
        ingestion_tasks[task_id] = {"status": "processing", "tenant_id": request_data.tenant_id}
        
        # Run pipeline in background
        background_tasks.add_task(run_ingestion, task_id, payload)
        
        return {"task_id": task_id, "status": "accepted", "message": "Ingestion started in background."}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/query")
async def query_system(payload: Dict[str, Any]):
    try:
        # Apply payload context
        request_data = RequestPayload.from_dict(payload)
        Config.apply_payload(request_data)
        
        query_text = request_data.initial_payload.query
        if not query_text:
            raise HTTPException(status_code=400, detail="Query text is required in payload.")
            
        agent = QueryAgent()
        result = agent.run(query_text)
        
        if "error" in result:
             raise HTTPException(status_code=500, detail=result["error"])

        # Create Export links
        exporter = ExportAgent()
        report_files = exporter.run(result.get("answer", ""))
        
        base_url = Config.BASE_URL
        download_links = {}
        for fmt, fname_or_url in report_files.items():
            if fname_or_url.startswith("http"):
                download_links[fmt] = fname_or_url
            else:
                download_links[fmt] = f"{base_url}/reports/{fname_or_url}"

        return {
            "tenant_id": request_data.tenant_id,
            "query": query_text,
            "response": {
                "answer": result.get("answer"),
                "thought_process": result.get("thought_process"),
                "sources": result.get("sources", []),
                "download_links": download_links,
                "metadata": {
                    "context_chunks_used": result.get("context_used", 0)
                }
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status/{task_id}")
async def get_status(task_id: str):
    if task_id not in ingestion_tasks:
        raise HTTPException(status_code=404, detail="Task not found.")
    return ingestion_tasks[task_id]

def run_ingestion(task_id: str, payload: dict):
    try:
        orchestrator = PipelineOrchestrator()
        orchestrator.run_pipeline(payload)
        ingestion_tasks[task_id]["status"] = "completed"
    except Exception as e:
        ingestion_tasks[task_id]["status"] = "failed"
        ingestion_tasks[task_id]["error"] = str(e)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
