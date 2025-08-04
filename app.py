import os
import shutil
import fitz  # PyMuPDF
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.security import OAuth2PasswordBearer
from olmocr.pipeline import PDFToTextOCR

# Configuration: load API key from env or use default
API_KEY = os.getenv("API_KEY", "mysecretkey123")  # replace with secure key in production
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")  # Not actually providing a token endpoint, we use this for header parsing

app = FastAPI(title="olmOCR OCR Service", description="API for OCR on PDFs using olmOCR", version="1.0.0")

# Initialize the olmOCR pipeline once at startup (loads model into memory/GPU)
try:
    ocr_pipeline = PDFToTextOCR()  # uses default model (7B) and default processor
except Exception as e:
    # If model files are not present, this will download from HuggingFace (needs internet or preloaded model)
    print("Error initializing olmOCR pipeline:", e)
    raise

def verify_token(token: str = Depends(oauth2_scheme)):
    """Dependency to verify API token."""
    if token != API_KEY:
        # Invalid or missing token
        raise HTTPException(status_code=401, detail="Unauthorized")
    return token

@app.post("/ocr/text", summary="OCR PDF to text (Markdown)", response_class=StreamingResponse)
def ocr_to_text(file: UploadFile = File(...), plain: bool = False, token: str = Depends(verify_token)):
    """
    OCR the uploaded PDF and return the extracted text. By default, preserves Markdown formatting.
    Set ?plain=true to strip Markdown and return plain text.
    """
    # Save uploaded PDF to a temporary file
    tmp_input_path = f"/tmp/ocr_input_{os.getpid()}_{file.filename}"
    with open(tmp_input_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    # Run olmOCR pipeline on the PDF
    result = ocr_pipeline(tmp_input_path)  # This returns an object with .pages (list of page results)
    # Gather text from all pages
    texts = [page.text for page in result.pages]  # Each page.text is the OCR text (markdown formatted)
    full_text = "\n\n".join(texts)
    # Optionally strip markdown to plain text if requested
    if plain:
        # A simple way to remove markdown syntax – for robust handling, use a markdown parser if needed
        import re
        full_text_plain = re.sub(r'[\*_`\[\]#>-]+', '', full_text)  # remove typical markdown characters
        full_text_plain = re.sub(r'\n{2,}', '\n\n', full_text_plain)  # normalize newlines
        full_text = full_text_plain
    # Stream the text back (as plain text utf-8)
    return StreamingResponse(iter([full_text]), media_type="text/plain")

@app.post("/ocr/json", summary="OCR PDF to JSON (per page text)", response_class=JSONResponse)
def ocr_to_json(file: UploadFile = File(...), token: str = Depends(verify_token)):
    """
    OCR the uploaded PDF and return a JSON with text and metadata for each page.
    """
    # Save to temp file
    tmp_input_path = f"/tmp/ocr_input_{os.getpid()}_{file.filename}"
    with open(tmp_input_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    # Run OCR
    result = ocr_pipeline(tmp_input_path)
    pages_data = []
    for i, page in enumerate(result.pages, start=1):
        page_info = {
            "page_number": i,
            "text": page.text
        }
        # Include additional metadata if available (e.g., flags for tables/diagrams)
        if hasattr(page, "is_table"):
            page_info["is_table"] = page.is_table
        if hasattr(page, "is_diagram"):
            page_info["is_diagram"] = page.is_diagram
        # Note: Precise bounding boxes are not provided by olmOCR yet:contentReference[oaicite:8]{index=8}
        # We could add an empty list or placeholder here if needed:
        # page_info["bounding_boxes"] = None
        pages_data.append(page_info)
    return {"pages": pages_data}

@app.post("/ocr/pdf", summary="OCR PDF and return searchable PDF", response_class=FileResponse)
def ocr_to_pdf(file: UploadFile = File(...), token: str = Depends(verify_token)):
    """
    OCR the uploaded PDF and return a new PDF with an invisible text layer (searchable PDF).
    """
    tmp_input_path = f"/tmp/ocr_input_{os.getpid()}_{file.filename}"
    tmp_output_path = f"/tmp/ocr_output_{os.getpid()}_{file.filename}"
    # Save uploaded file
    with open(tmp_input_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    # Run OCR to get text content
    result = ocr_pipeline(tmp_input_path)
    texts = [page.text for page in result.pages]
    # Load original PDF with PyMuPDF
    doc = fitz.open(tmp_input_path)
    if len(doc) != len(texts):
        # (In case of page count mismatch, adjust; ideally they match.)
        print("Warning: page count mismatch between PDF and OCR output.")
    for page_index, page in enumerate(doc):
        if page_index < len(texts):
            text = texts[page_index]
            # Insert the text in an invisible layer covering the whole page
            # Using color=None (invisible text) and overlay=True so it doesn't obscure original content
            page.insert_textbox(page.rect, text, fontname="helv", fontsize=8, color=None, overlay=True)
    # Save the modified PDF
    doc.save(tmp_output_path)
    doc.close()
    # Return the new PDF file
    return FileResponse(tmp_output_path, media_type="application/pdf", filename=f"ocr_{file.filename}")
