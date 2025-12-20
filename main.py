# main.py
import torch
from fastapi import FastAPI, HTTPException 
import ai

# ----------------------------
# FastAPI App
# ----------------------------
app = FastAPI(
    title="BGE-M3 Embedding Service",
    description="Local embedding API using BGE-M3 and FastAPI",
    version="1.0"
)

# ----------------------------
# API 路由
# ----------------------------
@app.post("/embed", response_model=ai.EmbedResponse)
async def embed(request: ai.EmbedRequest):
    try:
        resp = ai.embed(request)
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
        "device": device,
        "model": MODEL_NAME,
        "cuda_available": torch.cuda.is_available(),
        "gpu_memory": f"{torch.cuda.memory_allocated() / 1e9:.2f} GB" if torch.cuda.is_available() else "N/A"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8008, workers=1)