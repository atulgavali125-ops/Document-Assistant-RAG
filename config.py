import os
from dotenv import load_dotenv

load_dotenv()
LOCAL_STORAGE_DIR = "C:/2026/PDF_RAG/storage/docs/"
FAISS_INDEX_DIR = "C:/2026/PDF_RAG/storage/faiss_index/"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
DEFAULT_MODEL = "openai/gpt-oss-20b"

HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

os.makedirs(LOCAL_STORAGE_DIR, exist_ok=True)
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)