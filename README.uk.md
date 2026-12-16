# embeddings-quantizer

[English](README.md) · [Українська](README.uk.md)

Рушій векторного квантування на NumPy та **FastAPI** із підтримкою SQ8 (`ScalarQuantizer8Bit`), 1-бітного бінарного квантування (`BinaryQuantizer` + пошук Хеммінга) та Product Quantization (`ProductQuantizer` K-Means + ADC).

---

## Швидкий старт

```bash
pip install -r requirements.txt
uvicorn quantizer.api:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## Тестування та лінтинг

```bash
pip install -r requirements.txt pytest ruff httpx
ruff check .
pytest -v tests/
```

## Ліцензія

[MIT](LICENSE)
