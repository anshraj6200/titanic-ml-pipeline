FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY titanic ./titanic
COPY api ./api
COPY data ./data
COPY web ./web
# Train inside the image so the pickled model matches the installed scikit-learn.
RUN python -m titanic.train
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
