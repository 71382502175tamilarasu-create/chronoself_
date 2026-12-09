FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY docs ./docs
COPY artifacts ./artifacts
COPY frontend/dist ./frontend/dist

RUN pip install --no-cache-dir .

EXPOSE 8000

CMD ["uvicorn", "chronoself.api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
