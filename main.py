# main.py
 
import asyncio
from contextlib import asynccontextmanager
import logging
import time
from typing import override
import torch
from fastapi import FastAPI, HTTPException
from concurrent.futures import ThreadPoolExecutor
import ai
from fastapi.middleware.gzip import GZipMiddleware 
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

class LogRequestsMiddleware(BaseHTTPMiddleware):
    @override
    async def dispatch(self, request, call_next):
        start = time.time()
        response = await call_next(request)
        process_time = time.time() - start
        logging.info(f"{request.method} {request.url.path} - {process_time:.3f}s")
        return response

# ----------------------------
# FastAPI App
# ----------------------------
executor = None

@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model, executor
    print("Loading BGE-M3 model...")
    ai.LoadModel()
    executor = ThreadPoolExecutor(max_workers=4)  # 根据 GPU 能力调整
    yield
    executor.shutdown()

app = FastAPI(
    title="BGE-M3 Embedding Service",
    description="Local embedding API using BGE-M3 and FastAPI",
    version="1.0",
    lifespan=lifespan
)
app.add_middleware(GZipMiddleware, minimum_size=1000) 
# app.add_middleware(TrustedHostMiddleware, allowed_hosts=["your-api.example.com", "*.example.com"])
app.add_middleware(LogRequestsMiddleware)

# ----------------------------
# API 路由
# ----------------------------
@app.post("/embed", response_model=ai.EmbedResponse)
async def embed(request: ai.EmbedRequest):
    try:
        loop = asyncio.get_event_loop()
        resp = await loop.run_in_executor(
            executor,
            ai.embed,
            request
        ) 
        return resp
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding error: {str(e)}")

# ----------------------------
# 健康检查
# ----------------------------
@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "device": ai.device,
        "model": ai.MODEL_NAME,
        "cuda_available": torch.cuda.is_available(),
        "gpu_memory": f"{torch.cuda.memory_allocated() / 1e9:.2f} GB" if torch.cuda.is_available() else "N/A"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8088, workers=1, reload=False)
