FROM python:3.10-slim

WORKDIR /app
COPY Deployment/API/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

Copy ..

EXPOSE 8000
CMD ["uvicorn", "Deployment/API/main:app", "--host", "0.0.0.0", "--port", "8000"]