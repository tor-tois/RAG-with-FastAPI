from fastapi import FastAPI
from routers import router

app = FastAPI(
    title="RAG with FastAPI",
    description="Ask questions about uploaded PDF documents using RAG "
    "(Gemini embeddings + FAISS + Gemini LLM).",
    version="1.0.0",
)

app.include_router(router)


@app.get("/")
async def root():
    return {"message": "RAG with FastAPI is running", "docs": "/docs"}
