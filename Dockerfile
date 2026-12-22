FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements-inference.txt /app/requirements-inference.txt
RUN pip install --no-cache-dir -r /app/requirements-inference.txt
COPY . /app
EXPOSE 7860
CMD ["uvicorn", "ploto_api:app", "--host", "0.0.0.0", "--port", "7860"]
