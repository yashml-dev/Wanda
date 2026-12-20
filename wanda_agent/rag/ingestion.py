
import os
import hashlib
import fitz
import chromadb

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "chroma_db")


client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name="wanda_documents"
)


embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)


def ingest_pdf(pdf_path: str):

    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(pdf_path)

    filename = os.path.basename(pdf_path)

    # Remove old chunks if this file is re-uploaded
    collection.delete(
        where={"source": filename}
    )

    pdf = fitz.open(pdf_path)

    page_count = len(pdf)

    documents = []
    metadatas = []
    ids = []

    for page_number, page in enumerate(pdf, start=1):

        text = page.get_text("text").strip()

        if not text:
            continue

        chunks = splitter.split_text(text)

        for chunk_index, chunk in enumerate(chunks):

            documents.append(chunk)

            metadatas.append({
                "source": filename,
                "page": page_number
            })

            unique_id = hashlib.sha256(
                f"{filename}_{page_number}_{chunk_index}".encode()
            ).hexdigest()

            ids.append(unique_id)
    

    pdf.close()

    if not documents:
        raise ValueError(
            "No extractable text found. This may be a scanned PDF."
        )


    embeddings = embedding_model.encode(
        documents,
        normalize_embeddings=True,
        show_progress_bar=True
    ).tolist()


    batch_size = 100

    for start in range(0, len(documents), batch_size):

        end = start + batch_size

        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end]
        )

    

    return {
        "filename": filename,
        "pages": page_count,
        "chunks": len(documents),
        "status": "success"
    }


def delete_document_from_vector_db(filename: str):

    collection.delete(
        where={
            "source": filename
        }
    )

    return {
        "success": True,
        "message": f"Vectors for {filename} deleted."
    }
