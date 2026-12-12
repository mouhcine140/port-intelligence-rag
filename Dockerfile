FROM python:3.11-slim

WORKDIR /app

# CPU build of torch first: the default build pulls several GB of CUDA libraries.
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    || true
RUN pip install --no-cache-dir -r requirements.txt

# The app loads the embedding model offline, so it is downloaded at build time.
ARG EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

COPY . .

EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
