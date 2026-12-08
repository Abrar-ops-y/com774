FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY serve_app.py .
COPY models/v2-histgb-fe.joblib models/
EXPOSE 8000
CMD ["uvicorn", "serve_app:app", "--host", "0.0.0.0", "--port", "8000"]
