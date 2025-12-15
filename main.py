import os
import time
import logging
from typing import Any, Dict, List, Optional, Tuple
from collections import OrderedDict

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from huggingface_hub import AsyncInferenceClient

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ml-wrapper")

HF_MODEL = os.getenv("HF_MODEL", "distilbert-base-uncased-finetuned-sst-2-english")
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
    labels: List[LabelOut]


def normalize_text(text: str) -> str:
    s = " ".join(text.strip().split())
    return s.lower()



class TTLCache:
    def __init__(self, max_items: int, ttl_s: int):
        self.max_items = max_items
        self.ttl_s = ttl_s
        self._data: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()

    def get(self, request_str: str) -> Optional[Any]:
        now = time.time()
        item = self._data.get(request_str)
        if item is None:
            return None
        ts, value = item
        if now - ts > self.ttl_s:
            try:
                del self._data[request_str]
            except KeyError:
                pass
            return None
        self._data.move_to_end(request_str)
        return value

    def set(self, request_str: str, value: Any) -> None:
        now = time.time()
        self._data[request_str] = (now, value)
        self._data.move_to_end(request_str)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)


cache = TTLCache(max_items=CACHE_MAX_ITEMS, ttl_s=CACHE_TTL_S)


async def call_hf_inference(inp:str) -> list[tuple[str,float]]:
    """
    Used to call HF as inference provider
    out: list[tuple[str,float]], example: [('NEGATIVE', 0.9989), ('POSITIVE', 0.0010)]
    """
    client = AsyncInferenceClient(
        provider="hf-inference",
        api_key=HF_TOKEN,
    )
    result = await client.text_classification(
        text = inp,
        model=HF_MODEL
    )
    
    return [(r.label, r.score) for r in result]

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

    cached_value = cache.get(normalized)
    if cached_value is not None:
        return AnalyzeOut(
            model=HF_MODEL,
            cached=True,
            input=inp.text,
            normalized=normalized,
            labels=[LabelOut(**x) for x in cached_value],
        )

    try:
        raw = await call_hf_inference(normalized)
        labels = to_unified_labels(raw)
        cache.set(normalized, labels)
        return AnalyzeOut(
            model=HF_MODEL,
            cached=False,
            input=inp.text,
            normalized=normalized,
            labels=[LabelOut(**x) for x in labels],
        )
    except httpx.TimeoutException:
        logger.exception("Upstream timeout")
        raise HTTPException(
            status_code=504,
            detail="Upstream ML API timed out. Try again later or reduce text size.",
        )
    except httpx.HTTPStatusError as e:
        logger.exception("Upstream HTTP error: %s", str(e))
        raise HTTPException(
            status_code=502,
            detail="Upstream ML API returned an error. Check API token, rate limits, or model availability.",
        )
    except Exception as e:
        logger.exception("Unexpected error: %s", str(e))
        raise HTTPException(
            status_code=500,
            detail="Internal error while processing the request.",
        )



