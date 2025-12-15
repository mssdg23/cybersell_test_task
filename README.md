# simple-classifier service
Wrapper around the public Hugging Face Inference API. The service accepts text, normalizes it, calls an external sentiment-classification model, standardizes the response, and caches results by normalized text. The response includes a `cached` flag showing whether the result came from cache.

Get a token in your Hugging Face account:
Profile → Access Tokens → + Create new token → User Permission: Inference: Make calls to inference providers → Create Token.

# Fast startup with Docker
0) Create a `.env` file with the HF_TOKEN value at the project root.
1) `docker build -t simple-classifier .`
2) `docker run --rm --name simple-classifier-app -p 8000:8000 -e HF_TOKEN="hf_xxx" simple-classifier`
   or, if `.env` is present:
   `docker run --rm --name simple-classifier-app -p 8000:8000 --env-file .env simple-classifier`
3) `curl -X POST http://127.0.0.1:8000/analyze -H "Content-Type: application/json" -d '{"text":"I love this product!"}'`
   or open `http://127.0.0.1:8000/docs`
4) To run tests inside of the container (open another console in the same folder): `docker exec -it simple-classifier-app uv run python -m pytest tests`
### Example .env
```
LOG_LEVEL=INFO
HF_TOKEN=hf_WFG4xAilvf  # required
HF_MODEL=cardiffnlp/twitter-xlm-roberta-base-sentiment
HF_TIMEOUT_S=8.0
CACHE_MAX_ITEMS=512
CACHE_TTL_S=600
```

---

# Other
By default we use HF as the inference provider and the model:
https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest

### Run locally
- Start app: `uv run uvicorn main:app --env-file .env`
- Run other files: `uv run --env-file .env some.py`

### Tests
- `python -m pytest tests/test_naive.py`
- With logs: `python -m pytest tests/test_naive.py -s --log-cli-level=INFO`

### Schemas - analyze/
- `GET /health` → `{"ok": true}`
- `POST /analyze`
  - Body: `{"text": "<string 1..10000 chars>"}`
  - Response: `{"model": "...", "cached": bool, "input": "...", "normalized": "...", "labels": [{"label": "...", "score": float}]}`

### Error handling - analyze/
- 422: invalid input (missing `text`, empty string, too long).
- 502: HF provider error.
- 504: HF timeout.
- 500: misconfiguration (e.g., missing `HF_TOKEN`).

