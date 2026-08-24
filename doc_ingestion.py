import os
import logging
from typing import Optional, List, Dict, Any
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import config
from dotenv import load_dotenv

load_dotenv()
logging.getLogger("faiss.loader").setLevel(logging.WARNING)
# --- Configure Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler()  # Force output to terminal stream
    ]
)
logger = logging.getLogger("DocIngestion")


# Global reference for memory caching
_EMBEDDING_MODEL: Optional[HuggingFaceEmbeddings] = None
# To lazy loading inside the getter:
_vectorstore = None

def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = load_vectorstore()  # Loads on first request instead of app startup
    return _vectorstore

def get_embedding_model() -> HuggingFaceEmbeddings:
    """Returns a singleton instance of the HuggingFace Embedding Model to prevent reloading."""
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        logger.info("Initializing HuggingFace Embedding Model...")
        _EMBEDDING_MODEL = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu", }
        )
        logger.info("Embedding model loaded successfully.")
    return _EMBEDDING_MODEL


def load_and_parse_pdf(storage_dir: str) -> List[Document]:
    """Parses local PDF files into raw LangChain Document objects using PyMuPDF."""
    if not os.path.exists(storage_dir):
        logger.error(f"Target directory does not exist: {storage_dir}")
        raise FileNotFoundError(f"Target directory not found at: {storage_dir}")
    
    documents = []
    pdf_files = [f for f in os.listdir(storage_dir) if f.endswith(".pdf")]
    
    if not pdf_files:
        logger.warning(f"No PDF files found inside {storage_dir}")
        return documents

    for pdf_path in pdf_files:
        full_pdf_path = os.path.join(storage_dir, pdf_path)
        logger.info(f"Parsing PDF file: {pdf_path}")
        try:
            loader = PyMuPDFLoader(full_pdf_path)
            docs = loader.load()
            documents.extend(docs)
            logger.info(f"Loaded {len(docs)} pages from {pdf_path}")
        except Exception as e:
            logger.error(f"Failed to load {pdf_path}: {e}", exc_info=True)
            continue

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """Splits raw PDF documents into smaller context chunks recursively."""
    logger.info(f"Splitting {len(documents)} document pages into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    logger.info(f"Generated {len(chunks)} chunks.")
    return chunks


def process_and_index_pdf(storage_dir: str) -> Dict[str, Any]:
    """Complete ingestion pipeline: Loads PDF, chunks content, generates embeddings, 
    and saves/overwrites the local FAISS index.
    """
    try:
        logger.info("Starting ingestion pipeline...")
        
        # 1. Parse PDF
        documents = load_and_parse_pdf(storage_dir)
        if not documents:
            logger.error("No valid documents parsed. Ingestion aborted.")
            raise ValueError("No text content could be extracted from the provided PDF(s).")
            
        # 2. Chunk Text
        chunks = split_documents(documents)
        if not chunks:
            raise ValueError("Document splitting resulted in zero chunks.")

        # 3. Create FAISS Vector Store & Save Locally
        embeddings = get_embedding_model()
        logger.info("Generating FAISS vector store embeddings...")
        
        vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )
        vectorstore.save_local(config.FAISS_INDEX_DIR)
        
        msg = f"Successfully processed and indexed {len(chunks)} text chunks from PDF store."
        logger.info(msg)
        return {"message": msg, "num_chunks": len(chunks)}

    except Exception as e:
        logger.critical(f"Unhandled error during PDF ingestion: {e}", exc_info=True)
        raise e



def load_vectorstore() -> Optional[FAISS]:
    """Loads an existing local FAISS vector store index from disk."""
    index_file = os.path.join(config.FAISS_INDEX_DIR, "index.faiss")
    if not os.path.exists(index_file):
        logger.warning(f"No FAISS index found at {index_file}")
        return None

    embeddings = get_embedding_model()
    logger.info("Loading existing FAISS vector store from disk...")
    return FAISS.load_local(
        folder_path=config.FAISS_INDEX_DIR,
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )

# if __name__ == "__main__":
#     try:
#         result = process_and_index_pdf(config.LOCAL_STORAGE_DIR)
#         print(result["message"])
#     except Exception as e:
#         logger.error(f"Execution failed: {e}")