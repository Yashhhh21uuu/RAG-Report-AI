from typing import List, Tuple
import io
import os

from sentence_transformers import SentenceTransformer
import faiss
from transformers import pipeline
from pypdf import PdfReader
from docx import Document
from openpyxl import load_workbook


class TextExtractor:
    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".xlsx"}

    @staticmethod
    def get_extension(filename: str) -> str:
        return os.path.splitext(filename)[1].lower()

    @classmethod
    def supports(cls, filename: str) -> bool:
        return cls.get_extension(filename) in cls.SUPPORTED_EXTENSIONS

    @classmethod
    def extract(cls, filename: str, file_bytes: bytes) -> str:
        ext = cls.get_extension(filename)
        if ext in [".txt", ".md"]:
            return file_bytes.decode("utf-8", errors="ignore")
        if ext == ".pdf":
            return cls._extract_pdf(file_bytes)
        if ext == ".docx":
            return cls._extract_docx(file_bytes)
        if ext == ".xlsx":
            return cls._extract_xlsx(file_bytes)
        raise ValueError(f"Unsupported file type: {ext}")

    @staticmethod
    def _extract_pdf(file_bytes: bytes) -> str:
        reader = PdfReader(io.BytesIO(file_bytes))
        texts = []
        for page in reader.pages:
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                continue
        return "\n\n".join(texts)

    @staticmethod
    def _extract_docx(file_bytes: bytes) -> str:
        doc = Document(io.BytesIO(file_bytes))
        texts = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(texts)

    @staticmethod
    def _extract_xlsx(file_bytes: bytes) -> str:
        wb = load_workbook(filename=io.BytesIO(file_bytes), data_only=True)
        texts = []
        for sheet in wb.worksheets:
            for row in sheet.iter_rows(values_only=True):
                row_vals = [str(c) for c in row if c is not None]
                if row_vals:
                    texts.append(" | ".join(row_vals))
        return "\n".join(texts)


def simple_chunk_text(text: str, max_chars: int = 800, overlap: int = 150) -> List[str]:
    """
    Very simple character-based chunking with overlap.
    This keeps the implementation dependency-light and robust to any language.
    """
    cleaned = text.replace("\r", " ").strip()
    if not cleaned:
        return []
    chunks: List[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(start + max_chars, n)
        chunk = cleaned[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return [c.strip() for c in chunks if c.strip()]


class SimpleRAG:
    """
    Minimal RAG-style pipeline:
    1. Extract text from the uploaded file.
    2. Chunk the text.
    3. Embed chunks with SentenceTransformers.
    4. Build a FAISS index in memory.
    5. Retrieve top-k relevant chunks.
    6. Use a local, open-source model (via transformers) to generate a one-page report.
    """

    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        generator_model_name: str = "google/flan-t5-base",
        device: str | int | None = None,
    ):
        # Embedding model (small, fast, good quality)
        self.embed_model = SentenceTransformer(embedding_model_name, device=device)

        # Text-generation / summarization model
        # FLAN-T5 works well for "summarize" style instructions.
        self.generator = pipeline(
            "text2text-generation",
            model=generator_model_name,
            device=device if isinstance(device, int) else -1,
        )

        self.index: faiss.Index | None = None
        self.chunks: List[str] = []

    def build_index(self, chunks: List[str]) -> None:
        if not chunks:
            raise ValueError("No chunks to index.")
        embeddings = self.embed_model.encode(chunks, show_progress_bar=False)

        # Ensure float32 for FAISS
        import numpy as np
        embeddings = np.asarray(embeddings, dtype="float32")

        d = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(d)
        self.index.add(embeddings)
        self.chunks = chunks

    def retrieve(self, query: str, top_k: int = 8) -> List[Tuple[int, float, str]]:
        if self.index is None or not self.chunks:
            raise RuntimeError("Index not built. Call build_index() first.")

        # Encode query to embedding (1 x d), ensure float32 for FAISS
        import numpy as np
        q_emb = self.embed_model.encode([query])
        q_emb = np.asarray(q_emb, dtype="float32")

        k = min(top_k, len(self.chunks))
        # ✅ Correct FAISS call: positional args only
        distances, indices = self.index.search(q_emb, k)

        results: List[Tuple[int, float, str]] = []
        for idx, dist in zip(indices[0], distances[0]):
            results.append((int(idx), float(dist), self.chunks[int(idx)]))
        return results

    def generate_report(self, context_chunks: List[str], max_new_tokens: int = 512) -> str:
        """
        Use the generator to produce a one-page style report.
        We pass a focused instruction plus the selected context.
        """
        context = "\n\n".join(context_chunks)
        prompt = (
            "You are an AI analyst. Read the provided document content and write a clear, concise, "
            "one-page report (around 400–600 words). The report should include:\n"
            "- A short overview\n"
            "- Key points or findings\n"
            "- Risks or limitations (if any)\n"
            "- Actionable suggestions or next steps\n\n"
            "Document content:\n"
            f"{context}\n\n"
            "Now write the report:"
        )

        outputs = self.generator(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        text = outputs[0]["generated_text"].strip()
        return text

    def run_pipeline(self, filename: str, file_bytes: bytes) -> str:
        if not TextExtractor.supports(filename):
            raise ValueError(
                f"Unsupported file type. Supported: {', '.join(sorted(TextExtractor.SUPPORTED_EXTENSIONS))}"
            )

        raw_text = TextExtractor.extract(filename, file_bytes)
        if not raw_text or not raw_text.strip():
            raise ValueError("Could not extract any text from the file.")

        chunks = simple_chunk_text(raw_text)
        if not chunks:
            raise ValueError("Document is empty after cleaning.")

        self.build_index(chunks)

        # For an automatic report, we use a generic query.
        query = "Summarize this document and highlight the most important insights and actions."
        retrieved = self.retrieve(query=query, top_k=8)
        top_chunks = [c for _, _, c in retrieved]

        report = self.generate_report(top_chunks)
        return report
