FROM python:3.11.18-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.lock ./
RUN pip install --no-deps -r requirements.lock && pip check
COPY pytest.ini ./
COPY src ./src
COPY tests ./tests
CMD ["sh", "-c", "python -m pytest -q && python -m src.runner"]
