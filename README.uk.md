# embeddings-quantizer

[English](README.md) · [Українська](README.uk.md)

[![CI](https://github.com/txltedxgod/embeddings-quantizer/actions/workflows/ci.yml/badge.svg)](https://github.com/txltedxgod/embeddings-quantizer/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-3DA639.svg)

Рушій векторного квантування на NumPy та **FastAPI** із підтримкою SQ8 (`ScalarQuantizer8Bit`), 1-бітного бінарного квантування (`BinaryQuantizer` + пошук Хеммінга) та Product Quantization (`ProductQuantizer` K-Means + ADC).

## Ключові особливості

- **Чітка структура на Python** — основні компоненти зосереджені в `.ruff_cache/ (0.17.5, CACHEDIR.TAG)`.
- **Автоматична перевірка** — локальні тести та GitHub Actions CI.
- **HTTP API** — надає `4` маршрутів, зокрема `GET /health`.

---

## Архітектура

```mermaid
flowchart LR
    CLI[Клієнт / HTTP] --> API[FastAPI / Точка входу]
    API --> SVC[Основна логіка та сховище]
```

## Структура проєкту

```text
.ruff_cache/ (0.17.5, CACHEDIR.TAG)
CONTRIBUTING.md
Dockerfile
Makefile
SECURITY.md
docker-compose.yml
pyproject.toml
quantizer/ (__init__.py, api.py, pq.py, sq8.py)
requirements.txt
tests/ (test_quant.py)
```

## Швидкий старт

```bash
pip install -r requirements.txt
uvicorn quantizer.api:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## Ендпоїнти API

- `GET /health`
- `POST /api/v1/quantize`
- `POST /api/v1/quantize/binary`
- `POST /api/v1/pq/fit-encode`

## Тестування

```bash
ruff check .
pytest -v tests/
```

## Ліцензія

[MIT](LICENSE)
