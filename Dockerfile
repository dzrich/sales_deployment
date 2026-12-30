# Runtime / base image
FROM python:3.11-slim
WORKDIR /app

# Python + dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Model + serving code
COPY model/ ./model/
COPY app.py .

# Start the API
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
