# Image du service de diagnostic : API FastAPI + modèle ONNX, sans PyTorch.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant que la liste ne change pas
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Seulement le code nécessaire au service, lisible par tous quels que soient
# les droits des fichiers sur la machine qui construit l'image
RUN mkdir -p src/data src/inference src/api models
COPY --chmod=644 src/__init__.py src/
COPY --chmod=644 src/data/__init__.py src/data/count_images.py src/data/sources.py src/data/
COPY --chmod=644 src/inference/__init__.py src/inference/decision.py src/inference/
COPY --chmod=644 src/api/__init__.py src/api/inference.py src/api/journal.py src/api/main.py src/api/conseils.json src/api/
COPY --chmod=644 models/effnet_b0_fonds.onnx models/

# Le service tourne avec un utilisateur sans droits d'administration
RUN useradd --create-home service && mkdir logs && chown service logs
USER service

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
