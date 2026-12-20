
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
import json
import os

from wanda_agent.rag.ingestion import ingest_pdf
from wanda_agent.rag.ingestion import (
    ingest_pdf,
    delete_document_from_vector_db
)




app = FastAPI(
    title="Wanda API",
    description="Backend API for Wanda AI Assistant",
    version="1.0.0"
)



BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "wanda_agent" / "data"

UPLOAD_DIR = DATA_DIR / "uploads"

REGISTRY_FILE = DATA_DIR / "documents.json"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)



MAX_FILE_SIZE = 20 * 1024 * 1024




def load_registry():

    if not REGISTRY_FILE.exists():
        return {"documents": []}

    with open(REGISTRY_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_registry(registry):

    temporary_file = REGISTRY_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)

    os.replace(temporary_file, REGISTRY_FILE)


def add_document(document):

    registry = load_registry()

    registry["documents"].append(document)

    save_registry(registry)




@app.get("/")
def home():

    return {
        "message": "Wanda API is running"
    }




@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    original_filename = Path(file.filename).name

    content = await file.read(MAX_FILE_SIZE + 1)
    await file.close()

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 20 MB limit."
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    document_id = str(uuid4())

    stored_filename = f"{document_id}.pdf"

    file_path = UPLOAD_DIR / stored_filename

    try:

        # Save PDF
        file_path.write_bytes(content)

        # Run existing RAG ingestion
        result = ingest_pdf(str(file_path))

        # Create registry record
        document = {
            "document_id": document_id,
            "original_filename": original_filename,
            "stored_filename": stored_filename,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "pages": result["pages"],
            "chunks": result["chunks"],
            "status": "indexed"
        }

        # Register document
        add_document(document)

        return {
            "success": True,
            "message": "Document uploaded and indexed successfully.",
            "document": document
        }

    except Exception as e:

        # Keep the file if ingestion succeeded but registry
        # persistence failed, so we don't lose the source PDF.
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(e)}"
        )



@app.get("/documents")
def list_documents():

    registry = load_registry()

    documents = registry["documents"]

    return {
        "total_documents": len(documents),
        "documents": documents
    }



@app.get("/documents/{document_id}")
def get_document(document_id: str):

    registry = load_registry()

    for document in registry["documents"]:

        if document["document_id"] == document_id:
            return document

    raise HTTPException(
        status_code=404,
        detail="Document not found."
    )


@app.delete("/documents/{document_id}")
def delete_document(document_id: str):

    registry = load_registry()

    # Find the document
    document = next(
        (
            item for item in registry["documents"]
            if item["document_id"] == document_id
        ),
        None
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    stored_filename = document["stored_filename"]

    file_path = UPLOAD_DIR / stored_filename

    # Step 1: Delete vectors from ChromaDB
    try:

        delete_document_from_vector_db(stored_filename)

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Vector deletion failed: {str(e)}"
        )

    # Step 2: Delete original PDF
    try:

        if file_path.exists():
            file_path.unlink()

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"PDF deletion failed: {str(e)}"
        )

    # Step 3: Remove registry entry
    registry["documents"] = [
        item for item in registry["documents"]
        if item["document_id"] != document_id
    ]

    try:

        save_registry(registry)

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Registry update failed: {str(e)}"
        )

    return {
        "success": True,
        "message": "Document and associated vectors deleted.",
        "document_id": document_id
    }
