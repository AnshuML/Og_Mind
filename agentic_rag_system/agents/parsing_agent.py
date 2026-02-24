import os
import base64
import requests
import PyPDF2
import csv
import json
import time
import urllib3
from bs4 import BeautifulSoup
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
from pathlib import Path
from agents.base_agent import BaseAgent
from config import Config

# Suppress SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Ollama configuration from Config
AUTH = (Config.OLLAMA_USERNAME, Config.OLLAMA_PASSWORD)
OLLAMA_HOST = Config.OLLAMA_HOST
OLLAMA_MODEL = Config.OLLAMA_LLM_MODEL
OCR_MODEL = Config.OCR_MODEL

def query_ollama(prompt: str, images: List[str] = None, model: str = None, retries: int = Config.OLLAMA_RETRIES) -> str:
    """Query Ollama with text or image prompts. Retries on 500/504 errors."""
    url = f"{OLLAMA_HOST}/api/generate"
    use_model = model or (OCR_MODEL if images else OLLAMA_MODEL)
    payload = {
        "model": use_model, 
        "prompt": prompt, 
        "stream": False,
        "options": {"num_ctx": Config.OLLAMA_NUM_CTX}
    }
    if images:
        payload["images"] = images

    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                url, auth=AUTH, json=payload,
                verify=False, timeout=120
            )
            if resp.status_code == 200:
                return resp.json().get("response", "")
            elif resp.status_code in (500, 504) and attempt < retries:
                print(f"Ollama error: {resp.status_code} — retrying ({attempt+1}/{retries})...")
                time.sleep(3 * (attempt + 1))
            else:
                print(f"Ollama error: {resp.status_code} - {resp.text[:200]}")
                return ""
        except Exception as e:
            if attempt < retries:
                print(f"Ollama request failed: {e} — retrying ({attempt+1}/{retries})...")
                time.sleep(3 * (attempt + 1))
            else:
                print(f"Ollama request failed: {e}")
                return ""
    return ""

@dataclass
class ParsingQualityMetrics:
    """Quality metrics for parsed content"""
    confidence_score: float
    text_extraction_accuracy: float
    table_detection_count: int
    ocr_confidence: Optional[float] = None
    structure_preservation_score: float = 0.0
    content_completeness: float = 0.0
    parsing_strategy: str = "standard"
    fallback_used: bool = False

class ParsingAgent(BaseAgent):
    def __init__(self):
        super().__init__("ParsingAgent")
        self.supported_extensions = {
            ".pdf", ".docx", ".doc", ".txt", ".csv", ".xlsx", ".xls", 
            ".pptx", ".ppt", ".jpg", ".jpeg", ".png", ".json", ".md", ".html"
        }
        self.auth = AUTH
        self.host = OLLAMA_HOST

    def run(self, file_paths: list):
        """Parse multiple files and return structured data"""
        parsed_data = []
        self.log(f"Starting parsing for {len(file_paths)} files")
        
        for file_path in file_paths:
            try:
                result = self._parse_file(file_path)
                if result and result.get("content"):
                    parsed_data.append(result)
                    self.log(f"Successfully parsed: {file_path}")
                else:
                    self.log(f"WARNING: No content extracted from {file_path}")
            except Exception as e:
                self.log(f"Error parsing {file_path}: {str(e)}")
                # Add fallback result
                parsed_data.append(self._create_error_result(file_path, str(e)))
        
        self.log(f"Parsing complete: {len(parsed_data)} files processed")
        return parsed_data

    def _parse_file(self, file_path: str) -> Dict[str, Any]:
        """Parse a single file based on its type"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        ext = os.path.splitext(file_path)[1].lower()
        self.log(f"Parsing file: {file_path} (extension: {ext})")
        
        if ext == ".pdf":
            return self._parse_pdf(file_path)
        elif ext in [".xlsx", ".xls"]:
            return self._parse_excel(file_path)
        elif ext in [".docx", ".doc"]:
            return self._parse_docx(file_path)
        elif ext in [".pptx", ".ppt"]:
            return self._parse_pptx(file_path)
        elif ext in [".txt", ".md"]:
            return self._parse_text(file_path)
        elif ext == ".csv":
            return self._parse_csv(file_path)
        elif ext == ".json":
            return self._parse_json(file_path)
        elif ext in [".html", ".xml"]:
            return self._parse_html(file_path)
        elif ext in [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".tif"]:
            return self._parse_image(file_path)
        else:
            # Generic fallback — try reading as text for any unknown type
            return self._parse_generic(file_path)

    def _parse_pdf(self, file_path: str) -> Dict[str, Any]:
        """Parse PDF files"""
        content = ""
        try:
            # Try PyPDF2 first
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        content += text + "\n"
            
            # If no content or very little, try OCR
            if len(content.strip()) < 50:
                self.log(f"PDF text extraction yielded little content, trying OCR for: {file_path}")
                ocr_content = self._ocr_pdf(file_path)
                if ocr_content and len(ocr_content.strip()) > len(content.strip()):
                    content = ocr_content
        
        except Exception as e:
            self.log(f"PDF parsing error, using OCR fallback: {e}")
            content = self._ocr_pdf(file_path)
        
        return self._create_result(file_path, content, "pdf", "pdf_parsing")

    def _ocr_pdf(self, file_path: str) -> str:
        """OCR for PDF files using Ollama with better prompts"""
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(file_path)
            ocr_text = ""
            
            for page_num in range(min(5, len(doc))):  # Limit to first 5 pages for performance
                page = doc.load_page(page_num)
                pix = page.get_pixmap()
                img_data = pix.tobytes("png")
                
                # Convert to base64 for Ollama
                encoded = base64.b64encode(img_data).decode('utf-8')
                
                # Better OCR prompt
                prompt = """You are an OCR assistant. Please extract ALL readable text from this image.
                Focus on:
                1. Any visible text content
                2. Numbers and dates
                3. Headers and titles
                4. Lists or bullet points
                
                Return the text exactly as it appears, maintaining line breaks where appropriate.
                If no text is visible, respond with "No text found in image".
                """
                
                page_text = query_ollama(prompt, [encoded], model=OCR_MODEL)
                if page_text and "No text found" not in page_text:
                    ocr_text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
            
            doc.close()
            return ocr_text
            
        except Exception as e:
            self.log(f"PDF OCR failed: {e}")
            return ""

    def _generate_statistics(self, headers: List[str], data: List[List[Any]]) -> str:
        """Generate statistical summary for tabular data"""
        if not headers or not data:
            return ""

        stats_parts = ["\n### Statistical Summary"]
        
        # Transpose data to get columns
        # Handle rows with different lengths safely
        num_cols = len(headers)
        columns = [[] for _ in range(num_cols)]
        
        for row in data:
            for i, val in enumerate(row):
                if i < num_cols:
                    columns[i].append(val)
        
        for idx, header in enumerate(headers):
            col_values = columns[idx]
            # Filter None/Empty
            valid_values = [v for v in col_values if v is not None and str(v).strip() != ""]
            
            if not valid_values:
                continue

            # Try numeric conversion
            numeric_values = []
            is_numeric = True
            for v in valid_values:
                try:
                    # Remove common currency/formatting symbols
                    clean_v = str(v).replace(",", "").replace("$", "").replace("₹", "").replace("%", "").strip()
                    if not clean_v: continue
                    numeric_values.append(float(clean_v))
                except ValueError:
                    is_numeric = False
                    break
            
            if is_numeric and numeric_values:
                total = sum(numeric_values)
                avg = total / len(numeric_values)
                field_stats = []
                field_stats.append(f"Column: '{header}'")
                field_stats.append(f"Type: Numeric")
                field_stats.append(f"Sum: {total:,.2f}")
                field_stats.append(f"Average: {avg:,.2f}")
                field_stats.append(f"Min: {min(numeric_values):,.2f}")
                field_stats.append(f"Max: {max(numeric_values):,.2f}")
                field_stats.append(f"Count: {len(numeric_values)}")
                stats_parts.append(" | ".join(field_stats))
            elif len(set(valid_values)) < 20 and len(valid_values) > 0:
                # Categorical summary for low cardinality columns
                counts = {}
                for v in valid_values:
                    counts[str(v)] = counts.get(str(v), 0) + 1
                top_values = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]
                top_str = ", ".join([f"{k} ({v})" for k, v in top_values])
                
                field_stats = []
                field_stats.append(f"Column: '{header}'")
                field_stats.append(f"Type: Categorical")
                field_stats.append(f"Unique Values: {len(counts)}")
                field_stats.append(f"Top Values: {top_str}")
                stats_parts.append(" | ".join(field_stats))
            
        return "\n".join(stats_parts) + "\n"

    def _parse_excel(self, file_path: str) -> Dict[str, Any]:
        """Parse Excel files"""
        try:
            # Try openpyxl first
            try:
                from openpyxl import load_workbook
                wb = load_workbook(file_path, read_only=True)
                content_parts = []
                
                for sheet_name in wb.sheetnames[:5]:  # Limit to first 5 sheets
                    ws = wb[sheet_name]
                    content_parts.append(f"\n=== Sheet: {sheet_name} ===\n")
                    
                    # Get data from worksheet
                    data = []
                    for row in ws.iter_rows(values_only=True):
                        # Filter out completely empty rows
                        if any(cell is not None and str(cell).strip() != "" for cell in row):
                            data.append([str(cell).strip() if cell is not None else "" for cell in row])
                    
                    if not data:
                        continue

                    # Assume first row is header
                    headers = data[0]
                    
                    # Generate Stats
                    stats_text = self._generate_statistics(headers, data[1:])
                    content_parts.append(stats_text)
                    
                    content_parts.append(f"Columns: {', '.join(headers)}")
                    content_parts.append(f"Total Records: {len(data)-1}")

                    # --- Smart Row Summarization ---
                    # Instead of just dumping "Value1, Value2", we make it descriptive:
                    # "Record 1: [Header1] is Value1, [Header2] is Value2..."
                    
                    for i, row in enumerate(data[1:], 1):
                        row_desc = []
                        # Focus on key identifiers for the sentence
                        town = "Unknown Town"
                        beat = "Unknown Beat"
                        rsm = "Unknown RSM"
                        sales = "0"
                        details = []

                        for h_idx, cell_val in enumerate(row):
                            if h_idx < len(headers) and cell_val is not None:
                                h_name = str(headers[h_idx]).strip()
                                val = str(cell_val).strip()
                                
                                # Match common keywords for town/area and sales
                                if any(kw in h_name.upper() for kw in ["TOWN", "AREA", "ZONE", "CITY"]):
                                    town = val
                                if any(kw in h_name.upper() for kw in ["BEAT"]):
                                    beat = val
                                if any(kw in h_name.upper() for kw in ["RSM", "CODE"]):
                                    rsm = val
                                if any(kw in h_name.upper() for kw in ["SALE", "AMOUNT", "TOTAL"]):
                                    sales = val
                                
                                row_desc.append(f"{h_name}: {val}")

                        sentence = f"In {town} ({beat}), recorded by RSM {rsm}, the Sales amount is {sales}. Full Record: {', '.join(row_desc)}."
                        content_parts.append(sentence)

                wb.close()
                return self._create_result(file_path, "\n".join(content_parts), "excel", "smart_excel_parsing")
            except ImportError:
                self.log("openpyxl not available, trying pandas fallback")
                import pandas as pd
                
                # Try reading with pandas
                df = pd.read_excel(file_path)
                content = f"Excel data:\n{df.to_string(index=False)}"
                return self._create_result(file_path, content, "excel", "excel_pandas")
                
        except Exception as e:
            self.log(f"Excel parsing error: {e}")
            return self._create_result(file_path, f"Error parsing Excel file: {str(e)}", "excel", "error")

    def _parse_docx(self, file_path: str) -> Dict[str, Any]:
        """Parse Word documents"""
        try:
            from docx import Document
            doc = Document(file_path)
            
            content_parts = []
            # Extract text from paragraphs
            for para in doc.paragraphs:
                if para.text.strip():
                    content_parts.append(para.text.strip())
            
            # Extract text from tables
            for table in doc.tables:
                content_parts.append("\n--- Table ---")
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        content_parts.append(" | ".join(row_text))
            
            return self._create_result(file_path, "\n".join(content_parts), "docx", "docx_parsing")
            
        except Exception as e:
            self.log(f"DOCX parsing error: {e}")
            return self._create_result(file_path, f"Error parsing Word document: {str(e)}", "docx", "error")

    def _parse_pptx(self, file_path: str) -> Dict[str, Any]:
        """Parse PowerPoint presentations"""
        try:
            from pptx import Presentation
            prs = Presentation(file_path)
            
            content_parts = []
            for i, slide in enumerate(prs.slides):
                content_parts.append(f"\n--- Slide {i+1} ---\n")
                
                # Extract text from shapes
                for shape in slide.shapes:
                    if hasattr(shape, "text_frame") and shape.text_frame:
                        text = shape.text_frame.text.strip()
                        if text:
                            content_parts.append(text)
                    
                    # Extract text from tables (use try-except as hasattr doesn't work reliably)
                    try:
                        if shape.has_table:
                            content_parts.append("\nTable:")
                            for row in shape.table.rows:
                                row_text = []
                                for cell in row.cells:
                                    if cell.text_frame and cell.text_frame.text.strip():
                                        row_text.append(cell.text_frame.text.strip())
                                if row_text:
                                    content_parts.append(" | ".join(row_text))
                    except AttributeError:
                        # Shape doesn't have table attribute, skip
                        pass
            
            return self._create_result(file_path, "\n".join(content_parts), "pptx", "pptx_parsing")
            
        except Exception as e:
            self.log(f"PPTX parsing error: {e}")
            return self._create_result(file_path, f"Error parsing PowerPoint: {str(e)}", "pptx", "error")

    def _parse_text(self, file_path: str) -> Dict[str, Any]:
        """Parse text files"""
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            return self._create_result(file_path, content, "text", "text_parsing")
        except Exception as e:
            self.log(f"Text parsing error: {e}")
            return self._create_result(file_path, f"Error reading text file: {str(e)}", "text", "error")

    def _parse_csv(self, file_path: str) -> Dict[str, Any]:
        """Parse CSV files"""
        try:
            content_parts = []
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                rows = list(reader)
                
                if rows:
                    headers = rows[0]
                    
                    # Generate Stats
                    stats_text = self._generate_statistics(headers, rows[1:])
                    content_parts.append(stats_text)
                    
                    content_parts.append(f"Columns: {', '.join(headers)}")
                    content_parts.append(f"Total Records: {len(rows)-1}")
                    
                    # --- Smart Row Summarization for CSV ---
                    for i, row in enumerate(rows[1:], 1):
                        row_desc = []
                        for h_idx, cell_val in enumerate(row):
                            if h_idx < len(headers) and cell_val and cell_val.strip():
                                header_name = headers[h_idx]
                                row_desc.append(f"{header_name}: {cell_val}")
                        
                        if row_desc:
                            content_parts.append(f"Record {i}: {', '.join(row_desc)}.")
            
            return self._create_result(file_path, "\n".join(content_parts), "csv", "smart_csv_parsing")
            
        except Exception as e:
            self.log(f"CSV parsing error: {e}")
            return self._create_result(file_path, f"Error parsing CSV: {str(e)}", "csv", "error")

    def _parse_json(self, file_path: str) -> Dict[str, Any]:
        """Parse JSON files"""
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                data = json.load(f)
            
            # Convert to readable format
            content = json.dumps(data, indent=2, ensure_ascii=False)
            return self._create_result(file_path, content, "json", "json_parsing")
            
        except Exception as e:
            self.log(f"JSON parsing error: {e}")
            return self._create_result(file_path, f"Error parsing JSON: {str(e)}", "json", "error")

    def _parse_html(self, file_path: str) -> Dict[str, Any]:
        """Parse HTML files"""
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                soup = BeautifulSoup(f, "html.parser")
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                
                # Get text content
                text = soup.get_text()
                # Clean up whitespace
                lines = (line.strip() for line in text.splitlines())
                chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                text = "\n".join(chunk for chunk in chunks if chunk)
                
                return self._create_result(file_path, text, "html", "html_parsing")
                
        except Exception as e:
            self.log(f"HTML parsing error: {e}")
            return self._create_result(file_path, f"Error parsing HTML: {str(e)}", "html", "error")

    def _parse_generic(self, file_path: str) -> Dict[str, Any]:
        """Generic fallback parser — reads any file as UTF-8 text."""
        ext = os.path.splitext(file_path)[1].lower()
        self.log(f"Using generic text parser for: {file_path} (type: {ext or 'unknown'})")
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            if not content.strip():
                content = f"[File: {os.path.basename(file_path)}] — No readable text content."
            return self._create_result(file_path, content, "generic", "generic_text")
        except Exception as e:
            self.log(f"Generic parsing error: {e}")
            return self._create_result(file_path, f"[File: {os.path.basename(file_path)}] Error: {str(e)}", "generic", "error")

    def _parse_image(self, file_path: str) -> Dict[str, Any]:
        """Parse image files: Attempt to extract both OCR Text AND Vision Description."""
        filename = os.path.basename(file_path)
        extracted_content_parts = []
        parsing_metrics = []
        
        try:
            with open(file_path, "rb") as f:
                img_data = f.read()
            encoded = base64.b64encode(img_data).decode("utf-8")
            
            # --- Part 1: OCR Extraction ---
            ocr_text_found = False
            ocr_prompt = (
                "You are an OCR assistant. Extract ALL readable text from this image. "
                "Include numbers, dates, headers, tables, and any structured information. "
                "Return the text exactly as it appears. "
                "If absolutely no text is visible, reply with exactly: NO_TEXT"
            )
            
            # Try OCR models in order
            for ocr_model in ["glm-ocr:latest", "qwen3-vl:latest"]:
                self.log(f"[Image] Trying OCR with {ocr_model} on {filename}...")
                ocr_result = query_ollama(ocr_prompt, [encoded], model=ocr_model)
                
                if ocr_result and "NO_TEXT" not in ocr_result.strip().upper() and len(ocr_result.strip()) > 10:
                    self.log(f"[Image] OCR success ({ocr_model}): {len(ocr_result)} chars")
                    self.log(f"[Image] DEBUG OCR CONTENT: {ocr_result[:200]}...") # Log first 200 chars
                    extracted_content_parts.append(f"### Extracted Text (OCR)\n{ocr_result}")
                    parsing_metrics.append(f"ocr_{ocr_model.split(':')[0]}")
                    ocr_text_found = True
                    break # Stop after first successful OCR
                else:
                    self.log(f"[Image] {ocr_model} found no text or failed.")

            # --- Part 2: ALways RUN Vision Description ---
            # Even if OCR found text, we want visual details (like hair color, scenes, etc.)
            vision_desc_found = False
            vision_prompt = (
                "Analyze this image in EXTREME detail. Capture EVERYTHING. "
                "1. Transcribe ALL text, numbers, and symbols visible. "
                "2. Describe every object, person, and background element. "
                "3. Note colors, textures, lighting, and layout. "
                "4. MENTION EVERY SMALL DETAIL: dots, marks, scratches, logos, tiny icons. "
                "5. Describe the condition of items (clean, dirty, folded, etc.). "
                "If there is a dot or a small mark, mention it explicitly. Leave nothing out."
            )
            
            # Using qwen3-vl as primary vision model
            for vision_model in ["qwen3-vl:latest", "llava:latest"]:
                self.log(f"[Image] Trying Vision Description with {vision_model}...")
                vision_result = query_ollama(vision_prompt, [encoded], model=vision_model)
                
                if vision_result and len(vision_result.strip()) > 20:
                    self.log(f"[Image] Vision description success ({vision_model}): {len(vision_result)} chars")
                    extracted_content_parts.append(f"### Visual Description\n{vision_result}")
                    parsing_metrics.append(f"vision_{vision_model.split(':')[0]}")
                    vision_desc_found = True
                    break # Stop after first successful vision description


            # Check if we have any extracted content
            if extracted_content_parts:
                content = "\n\n".join(extracted_content_parts)
                # Add local metadata as footer for completeness
                metadata_text = self._image_local_metadata(file_path, img_data)
                content += f"\n\n--- Image Metadata ---\n{metadata_text}"
                return self._create_result(file_path, content, "image", "ocr_or_vision")

            # --- Fallback: Local Metadata ---
            self.log(f"[Image] No text or description extracted from {filename}. Falling back to metadata.")
            content = self._image_local_metadata(file_path, img_data)
            return self._create_result(file_path, content, "image", "local_metadata")

        except Exception as e:
            self.log(f"Image parsing error: {e}")
            content = f"[Image file: {filename}] Could not be processed: {str(e)}"
            return self._create_result(file_path, content, "image", "error")

    def _image_local_metadata(self, file_path: str, img_data: bytes) -> str:
        """Extract image metadata locally using Pillow — no Ollama required."""
        filename = os.path.basename(file_path)
        size_kb = len(img_data) / 1024
        lines = [f"[Image file: {filename}]", f"File size: {size_kb:.1f} KB"]
        try:
            from PIL import Image as PILImage
            import io
            img = PILImage.open(io.BytesIO(img_data))
            lines.append(f"Dimensions: {img.width} x {img.height} pixels")
            lines.append(f"Format: {img.format or 'unknown'}")
            lines.append(f"Mode: {img.mode}")
            # EXIF data if available
            exif = getattr(img, '_getexif', lambda: None)()
            if exif:
                from PIL.ExifTags import TAGS
                for tag_id, value in list(exif.items())[:5]:
                    tag = TAGS.get(tag_id, tag_id)
                    lines.append(f"EXIF {tag}: {value}")
        except Exception:
            pass
        lines.append(f"Path: {file_path}")
        return "\n".join(lines)

    def _create_result(self, file_path: str, content: str, file_type: str, strategy: str) -> Dict[str, Any]:
        """Create standardized result format"""
        quality_metrics = self._validate_parsing_quality(content, file_path, strategy)
        
        return {
            "source": file_path,
            "content": content,
            "metadata": {
                "filename": os.path.basename(file_path),
                "file_extension": os.path.splitext(file_path)[1].lower(),
                "file_type": file_type,
                "parsing_strategy": strategy,
                "confidence_score": quality_metrics.confidence_score,
                "content_length": len(content),
                "parsing_timestamp": time.time()
            }
        }

    def _create_error_result(self, file_path: str, error_msg: str) -> Dict[str, Any]:
        """Create error result format"""
        return {
            "source": file_path,
            "content": f"[Parsing Error: {error_msg}]",
            "metadata": {
                "filename": os.path.basename(file_path),
                "file_extension": os.path.splitext(file_path)[1].lower(),
                "file_type": "error",
                "parsing_strategy": "error",
                "confidence_score": 0.0,
                "content_length": len(f"[Parsing Error: {error_msg}]"),
                "parsing_timestamp": time.time(),
                "error": True
            }
        }

    def _validate_parsing_quality(self, content: str, file_path: str, strategy: str) -> ParsingQualityMetrics:
        """Validate parsing quality"""
        text_length = len(content)
        word_count = len(content.split()) if content else 0
        sentence_count = content.count('.') + content.count('!') + content.count('?')
        
        # Calculate confidence based on content metrics
        confidence_score = min(
            (word_count / 100) * 0.4 +  # Text density
            (sentence_count / 20) * 0.3 +  # Structure
            (1.0 if text_length > 50 else text_length / 50) * 0.3,  # Completeness
            1.0
        )
        
        return ParsingQualityMetrics(
            confidence_score=confidence_score,
            text_extraction_accuracy=confidence_score,
            table_detection_count=content.count("|") // 3,  # Rough table detection
            structure_preservation_score=0.8 if sentence_count > 0 else 0.2,
            content_completeness=confidence_score,
            parsing_strategy=strategy,
            fallback_used=False
        )