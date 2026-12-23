FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py answer.py retrieve.py rerank.py ./
COPY src/phase5_generation.py ./src/phase5_generation.py
COPY faiss.index chunks.pkl ./

EXPOSE 7860
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","7860"]
