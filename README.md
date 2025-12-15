Минимальный сервис-обёртка над публичным ML API (Hugging Face Inference API). Он принимает текст, нормализует его, вызывает внешнюю модель классификации/тональности, приводит ответ к единому формату и кэширует результаты по нормализованному тексту. В ответе есть поле cached, показывающее был ли результат взят из кэша.

Локальный запуск: создай venv, установи зависимости из requirements.txt, затем запусти "uvicorn main:app --reload". Для работы без токена может хватить публичного доступа, но чаще нужен токен Hugging Face. Получи токен в аккаунте Hugging Face и установи переменную окружения HF_API_TOKEN. Модель можно сменить через HF_MODEL, по умолчанию используется distilbert-base-uncased-finetuned-sst-2-english.

Пример запроса: curl -X POST http://127.0.0.1:8000/analyze -H "Content-Type: application/json" -d '{"text":"I love this product!"}'.

Docker запуск: docker build -t ml-wrapper . затем docker run --rm -p 8000:8000 -e HF_API_TOKEN="..." ml-wrapper. Если токена нет, убери переменную, но будь готов к лимитам.

Тесты: pytest -q.


We are using hf as inference-provider and using model followed by this link:
https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest


Run: 
`uv run --env-file .env some.py`
`uv run uvicorn main:app --env-file .env`