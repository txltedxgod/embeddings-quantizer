# embeddings-quantizer

[English](README.md) · [Українська](README.uk.md)

NumPy and **FastAPI** vector quantization engine implementing SQ8 (`ScalarQuantizer8Bit`), 1-bit packed Binary (`BinaryQuantizer` + Hamming search), and Product Quantization (`ProductQuantizer` K-Means + ADC search).

---

## Quick Start

```bash
pip install -r requirements.txt
uvicorn quantizer.api:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## Testing & Linting

```bash
pip install -r requirements.txt pytest ruff httpx
ruff check .
pytest -v tests/
```

## License

[MIT](LICENSE)
