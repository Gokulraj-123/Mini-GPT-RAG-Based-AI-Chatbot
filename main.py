#fastapi backend
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from model import get_answer
import uvicorn

app = FastAPI(title="RAG Application", description="Retrieval-Augmented Generation API")

static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/", response_class=FileResponse)
def root():
    return static_dir / "index.html"

@app.get("/ask")
def ask(query: str):
    answer = get_answer(query)
    return {"response": answer}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)