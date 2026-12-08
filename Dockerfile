FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dépendances d'abord (meilleur cache Docker)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Uniquement les fichiers nécessaires à l'API
COPY app.py model_pipeline.py classifier.joblib ./

# Utilisateur non-root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
