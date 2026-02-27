import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .rag import SimpleRAG, TextExtractor

app = FastAPI(title="AI RAG Reporter", version="0.1.0")

# CORS so the simple frontend can call this API from another port
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str


class ReportResponse(BaseModel):
    filename: str
    report: str


# Create a single global RAG instance to reuse the loaded models.
# You can change model names via environment variables if you like.
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEN_MODEL = os.getenv("GEN_MODEL", "google/flan-t5-base")
DEVICE_ENV = os.getenv("TORCH_DEVICE")  # e.g. "cpu" or "cuda:0"

if DEVICE_ENV is None:
    # Use CPU by default (-1 in transformers pipeline); SentenceTransformer will pick device automatically.
    device = None
else:
    # If user specifies "cuda:0", we pass 0; if "cpu", we keep None (pipeline uses -1).
    device = 0 if DEVICE_ENV.startswith("cuda") else None

rag = SimpleRAG(embedding_model_name=EMBED_MODEL, generator_model_name=GEN_MODEL, device=device)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/analyze", response_model=ReportResponse)
async def analyze(file: UploadFile = File(...)) -> ReportResponse:
    filename = file.filename or "uploaded_file"
    if not TextExtractor.supports(filename):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported extensions: {', '.join(sorted(TextExtractor.SUPPORTED_EXTENSIONS))}",
        )

    try:
        contents = await file.read()
        report = rag.run_pipeline(filename, contents)
        return ReportResponse(filename=filename, report=report)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # Log or print e in a real app
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
