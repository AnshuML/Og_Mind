# Modular Agentic RAG System

A production-grade, modular Retrieval-Augmented Generation (RAG) system built with Python, supporting 14+ file formats with intelligent parsing and semantic search capabilities.

## 🌟 Features

### Multi-Format Document Support
- **Documents**: PDF, DOCX, DOC, PPTX, PPT, TXT, MD, HTML
- **Data Files**: XLSX, XLS, CSV, JSON
- **Images**: JPG, JPEG, PNG (with OCR via Ollama)

### Intelligent Processing Pipeline
- **7-Stage Modular Pipeline**: Ingestion → Parsing → Preprocessing → Chunking → Metadata → Embedding → Storage
- **Smart Excel Parsing**: Automatically detects data columns and generates natural language summaries for better semantic search
- **OCR Capability**: Extract text from images and scanned PDFs using Ollama's vision models
- **Semantic Search**: Vector-based retrieval with ChromaDB for accurate context retrieval

### Production-Ready
- ✅ Comprehensive file format support
- ✅ Clear logging at each pipeline stage
- ✅ Retry logic with exponential backoff
- ✅ Configurable LLM providers (Ollama)
- ✅ Modular architecture for easy maintenance

## 📋 Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai) installed and running
- Required models:
  - `llama3.2:latest` (LLM)
  - `nomic-embed-text:latest` (Embeddings)
  - `glm-ocr:latest` (OCR for images)

## 🚀 Installation


``

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure Environment
Create a `.env` file in the parent directory (`og_mind/.env`):
```env
OLLAMA_HOST=https://your-ollama-host:11433/
OLLAMA_USERNAME=your_username
OLLAMA_PASSWORD=your_password
OLLAMA_EMBED_MODEL=nomic-embed-text:latest
OLLAMA_LLM_MODEL=llama3.2:latest
OLLAMA_OCR_MODEL=glm-ocr:latest
```

Or use the default localhost configuration (no `.env` needed):
```python
# Default configuration in config.py
OLLAMA_HOST = "http://localhost:11434"
```

## 📖 Usage

### 🚀 Quick Start (Production Ingestion)
The fastest way to ingest all files in your `data` directory:
```powershell
python run_system.py
```

### 🔍 Chat & Query (Advanced Control)
Use `main.py` for interacting with the indexed data and advanced operations.

#### Ask a Question
```powershell
python main.py query --query "Your question here"
```

**Example:**
```powershell
python main.py query --query "tell me total sale of panvel?"
```

#### Batch Queries from File
Process multiple questions listed in a text file (one per line):
```powershell
python main.py query --file questions.txt
```

---

### 🛠️ Advanced Pipeline Commands
For manual control over the folder path or force-reprocessing files:

**Index a specific directory:**
```powershell
python main.py pipeline --path "C:\path\to\documents"
```

**Force re-index (overwrite existing data):**
```powershell
python main.py pipeline --path "C:\data" --force
```

Run batch queries:
```powershell
python main.py query --file questions.txt
```


### 🧪 Test Individual Agents (Debugging)
If you want to debug a specific stage, you can use the `test-agent` command. 

> [!IMPORTANT]
> The `test-agent` command is designed to **STOP** after the specified agent so you can inspect its specific output. It will NOT run the full pipeline.

**Available agents:**
- `connection` - Database connectivity
- `ingestion` - File discovery
- `parsing` - Content extraction
- `preprocessing` - Text cleaning
- `chunking` - Text splitting
- `metadata` - Metadata enrichment
- `embedding` - Vector generation
- `storage` - Vector DB persistence

**Example:**
```powershell
python main.py --path "C:\Users\anshu\Desktop\og_mind\data"
```

> [!NOTE]
> The `test-agent` command is designed for debugging. It will **intentionally stop** the pipeline after the specified agent so you can inspect its specific output. To run the full end-to-end pipeline, use the `pipeline` command instead.



## 🏗️ Architecture

### Pipeline Stages

```mermaid
graph LR
    A[Ingestion] --> B[Parsing]
    B --> C[Preprocessing]
    C --> D[Chunking]
    D --> E[Metadata]
    E --> F[Embedding]
    F --> G[Storage]
```

1. **Ingestion Agent**: Discovers all supported files in directory
2. **Parsing Agent**: Extracts content from various file formats
3. **Preprocessing Agent**: Cleans and normalizes text
4. **Chunking Agent**: Splits documents into manageable chunks (1000 chars)
5. **Metadata Agent**: Enriches chunks with keywords and file metadata
6. **Embedding Agent**: Generates vector embeddings using Ollama
7. **Storage Agent**: Stores embeddings in ChromaDB vector database

### Project Structure
```
agentic_rag_system/
├── agents/
│   ├── base_agent.py           # Base class for all agents
│   ├── ingestion_agent.py      # File discovery
│   ├── parsing_agent.py        # Multi-format parsing (14 formats)
│   ├── preprocessing_agent.py  # Text cleaning
│   ├── chunking_agent.py       # Text splitting with overlap
│   ├── metadata_agent.py       # Metadata enrichment
│   ├── embedding_agent.py      # Vector generation
│   ├── storage_agent.py        # ChromaDB storage
│   └── query_agent.py          # RAG query processing
├── orchestrator.py             # Pipeline coordinator
├── main.py                     # CLI entry point
├── config.py                   # Configuration management
├── requirements.txt            # Python dependencies
└── vector_db_data/            # ChromaDB storage (auto-created)
```

## 🔧 Configuration

### Main Configuration (`config.py`)
```python
class Config:
    # Ollama Settings
    OLLAMA_HOST = "https://gpu1.oginnovation.com:11433/"
    OLLAMA_EMBED_MODEL = "nomic-embed-text:latest"
    OLLAMA_LLM_MODEL = "llama3.2:latest"
    OCR_MODEL = "glm-ocr:latest"
    
    # Active Provider
    LLM_PROVIDER = "ollama"
    EMBED_PROVIDER = "ollama"
    
    # Chunking Settings
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Network Settings
    REQUEST_TIMEOUT = 1200  # 20 minutes
```

## 💡 Advanced Features

### Excel Intelligence
The system automatically:
- Detects town/sales columns in Excel files
- Generates natural language summaries
- Calculates aggregate statistics

**Example Summary Generated:**
```
This Excel sheet 'Sheet1' contains 16 records with columns: S.No, Date, 
Town/Area/Zone, Beat Id, SS Code, Dealer Code, Dealer Id, Senior Id, 
Sales. Data includes sales information for towns: THANE, PANVEL. 
Highest sales: PANVEL with 34511.58, Lowest sales: THANE with 1040.0.
```

### PowerPoint Parsing
- Extracts text from all slides
- Preserves slide structure
- Handles tables within presentations

### Image OCR
- Processes JPG, JPEG, PNG files
- Uses Ollama's vision models for text extraction
- Handles scanned documents and screenshots

## 🧪 Testing

Test the complete pipeline:
```powershell
# 1. Clear existing database
Remove-Item -Recurse -Force vector_db_data

# 2. Index sample documents
python main.py pipeline --path "C:\Users\anshu\Desktop\og_mind\data"

# 3. Run sample queries
python main.py query --query "tell me about shilpi roy?"
python main.py query --query "tell me total sales?"
```

## 📊 Example Queries & Results

### Query 1: Contact Information
**Query:** "Broker Contact Details?"

**Result:**
```
1st Escalation: Shrinath Poojary - shrinath.p@xperitusinsure.com - 7045789495
2nd Escalation: Vilas Sawant - vilas.s@xperitusinsure.com - 7304410911
```

### Query 2: Sales Analysis
**Query:** "Give me the town name which have maximum and minimum sales?"

**Result:**
```
Maximum sales: PANVEL with 34511.58
Minimum sales: THANE with 1040.0
```

### Query 3: Document Requirements
**Query:** "Document Required in Temporary disability (Weekly Compensation)?"

**Result:**
```
- Claim form duly filled up by the insured/Claimant
- Medical Bills (Original)
- Consultation papers, x-ray plate & report
- Original fitness certificate
- Letter from HR as employee certificate
- Salary Slips of three months
- Investigation reports
- Doctor's report/Disablement certificate
- Original Admission Discharge card if hospitalized
- Employee Leave proof & Details of Salary
- Copy of driving license (if person was driving)
- Employee Identity Proof
- Accident Proof – FIR, Panchnama, Factory inspection report
```

## 🛠️ Troubleshooting

### Issue: "No module named 'python-pptx'"
**Solution:**
```powershell
pip install python-pptx
```

### Issue: "Ollama connection error"
**Solution:**
1. Verify Ollama is running: `ollama serve`
2. Check host configuration in `config.py`
3. Test connection: `curl http://localhost:11434/api/version`

### Issue: "No embeddings generated"
**Solution:**
1. Pull required model: `ollama pull nomic-embed-text`
2. Verify model name in `config.py`

### Issue: Database locked or Needs Reset
**Solution:**
You can reset the database using the provided utility:
```powershell
python clear_db.py
```
Or manually:
```powershell
Remove-Item -Recurse -Force vector_db_data
Remove-Item -Force ingestion_state.json
```

## 🛠️ Maintenance Tools

### Inspect Database
View the contents of your vector database:
```powershell
python inspect_db.py
```

### Clear Database
Reset the vector database and ingestion state:
```powershell
python clear_db.py
```

## 🔐 Security Notes

- Never commit `.env` files with credentials
- Use environment variables for sensitive data
- Implement proper authentication for production deployments

## 📝 License

This project is proprietary and confidential.

## 👥 Contributors

- Development Team: One Global Innovation
- Contact: anshu@oginnovation.com

## 🚀 Production Deployment

For production deployment:
1. Use secure credential management
2. Implement logging and monitoring
3. Set up data backup for `vector_db_data/`
4. Configure firewall rules for Ollama host
5. Use load balancing for high-traffic scenarios

---
## inspect_db.py:it is a debugging tool that verifies whether your data (images, text, and metadata) has been correctly stored in the vector database.


#python main.py pipeline    ## run the complete pipelineS

**Built with by One Global Innovation**
