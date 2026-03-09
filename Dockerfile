FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY recommender/ recommender/
COPY api/ api/
COPY train.py .

# Pre-create models directory (populated by volume or build step)
RUN mkdir -p models data

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
