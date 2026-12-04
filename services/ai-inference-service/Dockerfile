FROM python:3.11-slim

WORKDIR /app
COPY services/ai-inference-service/requirements.txt .
RUN pip install --no-cache-dir --default-timeout=120 fastapi==0.162.7 uvicorn==0.54.0 pydantic==2.14.4 numpy==2.4.6 scipy==1.17.1 scikit-learn==1.9.1 joblib==1.6.0

COPY services/ai-inference-service/app ./app
COPY ml/models /app/models

ENV MODELS_DIR=/app/models
ENV AI_MODEL_NAME=logreg_v3
ENV AI_DEVICE=cpu

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
