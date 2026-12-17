# embeddings-quantizer

[English](README.md) · [Українська](README.uk.md)

[![CI](https://github.com/txltedxgod/embeddings-quantizer/actions/workflows/ci.yml/badge.svg)](https://github.com/txltedxgod/embeddings-quantizer/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-3DA639.svg)

NumPy and **FastAPI** vector quantization engine implementing SQ8 (`ScalarQuantizer8Bit`), 1-bit packed Binary (`BinaryQuantizer` + Hamming search), and Product Quantization (`ProductQuantizer` K-Means + ADC search).

## Highlights

- **Focused Python codebase** — structured around `.ruff_cache/ (0.17.5, CACHEDIR.TAG)`.
- **Automated verification** — includes local checks and GitHub Actions CI.
- **HTTP API** — exposes `4` documented route(s) including `GET /health`.

---

## Architecture

```mermaid
flowchart LR
    CLI[Client / HTTP] --> API[FastAPI / App Entrypoint]
    API --> SVC[Core Logic & Storage]
```

## Project layout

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

## Quick start

```bash
pip install -r requirements.txt
uvicorn quantizer.api:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## API endpoints

- `GET /health`
- `POST /api/v1/quantize`
- `POST /api/v1/quantize/binary`
- `POST /api/v1/pq/fit-encode`

## Testing

```bash
ruff check .
pytest -v tests/
```

## License

[MIT](LICENSE)
