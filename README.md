# simple-classifier service
Сервис-обёртка над публичным ML API (Hugging Face Inference API). Сервис принимает текст, нормализует его, вызывает внешнюю модель(hf_inference) классификации тональности, приводит ответ к единому формату и кэширует результаты по нормализованному тексту. В ответе есть поле cached, показывающее был ли результат взят из кэша.

Токен для генерации можно получить в личном кабинете своего hugging_face аккаунта :
Profile --> Access Tokens --> + Create new token --> User Permission: Inference: Make calls to inference providers (tick) --> Create Token

# Fast startup with docker:
0) create .env file with HF_TOKEN value at project root
1) `docker build -t simple-classifier`
2) `run --rm -p 8000:8000 -e HF_TOKEN="hf_xxx" simple-classifier` or with .env created before `docker run --rm -p 8000:8000 --env-file .env simple-classifier`
3) `curl -X POST http://127.0.0.1:8000/analyze -H "Content-Type: application/json" -d '{"text":"I love this product!"}` or go to `http://127.0.0.1:8000/docs`
 
### Example of .env file
```
LOG_LEVEL=INFO
HF_TOKEN=hf_WafSDFG4xAilvf # Обязательное поле
HF_MODEL=cardiffnlp/twitter-xlm-roberta-base-sentiment

HF_TIMEOUT_S=8.0 #seconds
CACHE_MAX_ITEMS=512 #number
CACHE_TTL_S=600 # seconds

```
---
---
# Other 
By default we are using hf as inference-provider and using model followed by this link:
https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest

## Эндпоинты
- `GET /health` → `{"ok": true}`
- `POST /analyze`
  - Тело: `{"text": "<строка 1..10000 символов>"}`
  - Ответ: `{"model": "...", "cached": bool, "input": "...", "normalized": "...", "labels": [{"label": "...", "score": float}]}`

## Обработка ошибок
- 422: невалидный ввод (нет поля `text`, пустая строка, слишком длинно).
- 502: ошибка провайдера HF.
- 504: таймаут HF.
- 500: неправильная конфигурация (например, не задан `HF_TOKEN`).

### Run Locally: 
to start application:
- `uv run uvicorn main:app --env-file .env`

for other files in the project:
- `uv run --env-file .env some.py`
### Tests:
- `python -m pytest tests/test_naive.py`

to see logs:
- `python -m pytest tests/test_naive.py -s --log-cli-level=INFO`