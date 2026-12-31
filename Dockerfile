FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY pyproject.toml ./
COPY crm_env ./crm_env
COPY tests ./tests
USER nobody
CMD ["sh", "-c", "python -m pytest -q -p no:cacheprovider && python -m crm_env cheats"]
