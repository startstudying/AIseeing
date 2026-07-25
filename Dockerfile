# AIseeing API 服务 Dockerfile
# FastAPI + CSL-PMNet + Agent + Twin,CPU 推理
FROM python:3.12-slim

WORKDIR /app

# 系统依赖(OpenCV 运行时需要)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 先装依赖(利用层缓存)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 再拷业务代码
COPY api/ ./api/
COPY models/ ./models/
COPY agent/ ./agent/
COPY twin/ ./twin/
COPY tools/ ./tools/
COPY rules/ ./rules/
COPY examples/ ./examples/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

# uvicorn 启动,CPU 即可,窗口级推理延迟低
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
