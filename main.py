import os
import time
import logging
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from huggingface_hub import AsyncInferenceClient
from async_lru import alru_cache

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("simple-classifier")

HF_MODEL = os.getenv("HF_MODEL", "cardiffnlp/twitter-xlm-roberta-base-sentiment")
HF_TOKEN = os.getenv("HF_TOKEN", "")

CACHE_MAX_ITEMS = int(os.getenv("CACHE_MAX_ITEMS", "512"))
CACHE_TTL_S = int(os.getenv("CACHE_TTL_S", "600"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN is not set")
    app.state.hf_client = AsyncInferenceClient(provider="hf-inference", api_key=HF_TOKEN)
    yield


app = FastAPI(title="Simple ML classifier", version="0.1.0", lifespan=lifespan)


class UpstreamTimeout(Exception):
    pass


class UpstreamError(Exception):
    pass

# pydantic schemas
class AnalyzeIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000, examples=['I like pizza!'])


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
    return " ".join(text.strip().split()).lower()


@alru_cache(maxsize=CACHE_MAX_ITEMS, ttl=CACHE_TTL_S)
async def call_hf_inference(normalized_text: str) -> list[tuple[str, float]]:
    client = app.state.hf_client
    result = await client.text_classification(text=normalized_text, model=HF_MODEL)
    return [(r.label, float(r.score)) for r in result]


async def analyze_text(inp: str) -> AnalyzeOut: # web adapter for hf inference to our app, to keep analyze/ endpoint thin
    normalized = normalize_text(inp)
    before = call_hf_inference.cache_info()
    try:
        pairs = await call_hf_inference(normalized)
    except (TimeoutError, asyncio.TimeoutError) as e:
        logger.exception("Upstream HF timeout: %s", str(e))
        raise UpstreamTimeout() from e
    except Exception as e:
        logger.exception("Upstream HF inference failed: %s", str(e))
        raise UpstreamError() from e
    after = call_hf_inference.cache_info()

    cached = after.hits > before.hits
    labels_out = [LabelOut(label=label, score=score) for (label, score) in pairs]

    return AnalyzeOut(
        model=HF_MODEL,
        cached=cached,
        input=inp,
        normalized=normalized,
        labels=labels_out,
    )

# Exception handlers
@app.exception_handler(UpstreamTimeout)
async def upstream_timeout_handler(request: Request, exc: UpstreamTimeout):
    return JSONResponse(status_code=504, content={"detail": "Upstream ML API timed out. Try again later."})


@app.exception_handler(UpstreamError)
async def upstream_error_handler(request: Request, exc: UpstreamError):
    return JSONResponse(status_code=502, content={"detail": "Upstream ML provider error. Try again later."})


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request: Request, exc: RuntimeError):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = None
    try:
        response = await call_next(request)
        return response
    finally:
        dur_ms = (time.time() - start) * 1000.0
        status = response.status_code if response is not None else "ERR"
        logger.info(f"Request {request.method} : {request.url.path} -> {status} in {dur_ms:.1f}ms")


@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/analyze", response_model=AnalyzeOut)
async def analyze(inp: AnalyzeIn):
    logger.info('analyze-endpoint: Received request to analyze the following text: : "%s" ', inp.text)
    answer = await analyze_text(inp.text)
    logger.info('analyze-endpoint: Completed Request with: %s', answer)
    return answer