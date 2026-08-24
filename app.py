import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import config
import uvicorn
from doc_ingestion import process_and_index_pdf
from backend import RAGBackend

app = FastAPI(title="Local PDF RAG Assistant API")
backend = RAGBackend()

class QueryRequest(BaseModel):
    user_id: str
    query: str

class QueryResponse(BaseModel):
    user_id: str
    intent: str
    rephrased_query: str
    response: str

@app.get("/")
async def root():
    return {"message": "Welcome to the Local PDF RAG Assistant API!"}

@app.post("/upload_pdf/")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed.")
    
    file_path = os.path.join(config.LOCAL_STORAGE_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    result = process_and_index_pdf(config.LOCAL_STORAGE_DIR)
    return {"status": "success", "filename": file.filename, "num_chunks": result["num_chunks"]}

@app.post("/query/", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    result = backend.run_rag_pipeline(request.user_id, request.query)
    return QueryResponse(
        user_id=request.user_id,
        intent=result["intent"],
        rephrased_query=result["rephrased_query"],
        response=result["response"]
    )

@app.post("/query_stream/")
async def process_query_stream(request: QueryRequest):
    return StreamingResponse(
        backend.stream_rag_pipeline(request.user_id, request.query),
        media_type="application/x-ndjson"
    )


@app.get("/history/{user_id}")
async def get_history(user_id: str):
    history_obj = backend.get_history(user_id)
    messages = [{"type": m.type, "content": m.content} for m in history_obj.messages]
    return {"user_id": user_id, "messages": messages}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)