import os
import time
import logging

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from huggingface_hub import AsyncInferenceClient
from async_lru import alru_cache

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ml-wrapper")

HF_MODEL = os.getenv("HF_MODEL", "cardiffnlp/twitter-xlm-roberta-base-sentiment")
HF_TOKEN = os.getenv("HF_TOKEN", "") 
HF_TIMEOUT_S = float(os.getenv("HF_TIMEOUT_S", "8.0"))

CACHE_MAX_ITEMS = int(os.getenv("CACHE_MAX_ITEMS", "512"))
CACHE_TTL_S = int(os.getenv("CACHE_TTL_S", "600"))

app = FastAPI(title="ML Wrapper Service", version="0.1.0")


# Pydantic models for request and repsonses
class AnalyzeIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)


class LabelOut(BaseModel):
    label: str
    score: float


class AnalyzeOut(BaseModel):
    model: str
    cached: bool
    input: str
    normalized: str
    labels: list[LabelOut]


def normalize_text(text: str) -> str:
    s = " ".join(text.strip().split())
    return s.lower()


@alru_cache(maxsize=CACHE_MAX_ITEMS, ttl=CACHE_TTL_S)
async def call_hf_inference(inp:str) -> list[tuple[str, float]]:
    """
    Used to call HF as inference provider
    out: list[tuple[str,float]], example: [('NEGATIVE', 0.9989), ('POSITIVE', 0.0010)]
    """
    if not HF_TOKEN:
        raise HTTPException(status_code=500, detail="HF_TOKEN is not set")

    try:
        aclient = AsyncInferenceClient(provider="hf-inference", api_key=HF_TOKEN)
        result = await aclient.text_classification(text=inp, model=HF_MODEL)
        return [(r.label, float(r.score)) for r in result]
    except TimeoutError:
        logger.exception("Upstream HF timeout")
        raise HTTPException(status_code=504, detail="Upstream ML API timed out. Try again later.")
    except Exception as e:
        logger.exception("Upstream HF inference failed: %s", str(e))
        raise HTTPException(status_code=502, detail="Upstream ML provider error. Try again later.")

@app.middleware("http") # Logs request method and endpoint with response status and timing to response
async def log_requests(request: Request, call_next):
    start = time.time()
    try:
        response = await call_next(request)
        return response
    finally:
        dur_ms = (time.time() - start) * 1000.0
        logger.info(f"Request {request.method} : {request.url.path} -> {response.status_code} in {dur_ms:.1f}ms")


@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/analyze", response_model=AnalyzeOut)
async def analyze(inp: AnalyzeIn):
    normalized = normalize_text(inp.text)

    before = call_hf_inference.cache_info()
    pairs = await call_hf_inference(normalized)
    after = call_hf_inference.cache_info()
    cached = after.hits > before.hits

    labels_out = [LabelOut(label=label, score=score) for (label, score) in pairs]

    return AnalyzeOut(
        model=HF_MODEL,
        cached=cached,
        input=inp.text,
        normalized=normalized,
        labels=labels_out)





