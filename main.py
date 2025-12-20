# main.py
import os
import torch   
import logging
import warnings
from FlagEmbedding import BGEM3FlagModel
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional 
from FlagEmbedding import BGEM3FlagModel
import time
import numpy as np
from transformers import AutoTokenizer


# 忽略特定的 tokenizer 警告
warnings.filterwarnings("ignore", message="You're using a XLMRobertaTokenizerFast tokenizer.*")

# 导入 pgvector 存储模块
import pgvector_storage
 
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("GPU count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Current GPU:", torch.cuda.get_device_name(0))
 
# ----------------------------
# 配置
# ----------------------------
MODEL_NAME = "BAAI/bge-m3"
local_model_path = r"D:\models\bge-m3"  # Windows 示例
if not os.path.exists(local_model_path):
    raise RuntimeError(f"Local model path not found: {local_model_path}")


tokenizer = AutoTokenizer.from_pretrained(local_model_path)

# 数据库配置
DATABASE_URL = "postgresql://postgres:abc12345@localhost:5432/dev"

# 日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

 # 根据是否有 GPU 自动选择设备
device = "cuda" if torch.cuda.is_available() else "cpu"
use_fp16 = True if device == "cuda" else False
# ----------------------------
# 加载模型（启动时一次性加载）
# ----------------------------
logger.info(f"Loading model '{local_model_path}' on device: {device}")
model = BGEM3FlagModel(local_model_path, trust_remote_code=True, use_fp16=use_fp16, device=device)

# 检查模型类型
print("Model type:", type(model).__name__)

# ----------------------------
# 初始化数据库管理器
# ----------------------------
logger.info(f"Initializing database connection to {DATABASE_URL}")
db_manager = pgvector_storage.DatabaseManager(DATABASE_URL)

# ----------------------------
# FastAPI App
# ----------------------------
app = FastAPI(
    title="BGE-M3 Embedding Service",
    description="Local embedding API using BGE-M3 and FastAPI",
    version="1.0"
)
# ----------------------------
# 请求/响应模型
# ----------------------------
class EmbedRequest(BaseModel):
    texts: List[str]
    batch_size: Optional[int] = 128
    max_length: Optional[int] = 8192  # BGE-M3 最大支持 8192
    return_dense: Optional[bool] = True
    return_sparse: Optional[bool] = True
    return_colbert: Optional[bool] = True
    is_query: Optional[bool] = False


class EmbedResponse(BaseModel):
    dense_vecs: Optional[List[List[float]]] = None
    lexical_weights: Optional[List[dict]] = None  # {token_id: weight}
    colbert_vecs: Optional[List[List[List[float]]]] = None
    processing_time_sec: float


# ----------------------------
# API 路由
# ----------------------------
@app.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Text list is empty.")

    for i, text in enumerate(request.texts):
        token_count = len(tokenizer.encode(text, add_special_tokens=True))
        if token_count > 8192:
            logger.warning(f"Text {i} has {token_count} tokens (>8192)! May be truncated.")
        else:
            logger.info(f"Text {i} has {token_count} tokens.")

    try:
        start = time.time() 
        result = None
        #  场景    	                Query 编码	                     Document 编码
        # 构建向量数据库（存文档）	    —	                         encode(documents)
        # 用户搜索（输入 query）    encode_queries([query])	             —
        # 问答系统（问题 → 文档）	encode_queries(questions)	     encode(passages)
        # 文本相似度（对称任务）	encode(texts)	                 encode(texts)

        # 重要原则：
        # 永远不要用 encode_queries 编码文档（会导致分布偏移）
        # 永远不要用 encode 编码用户查询（会降低检索效果）
        if request.is_query:
            result = model.encode_queries(
                request.texts,
                batch_size=request.batch_size,
                max_length=request.max_length,
                return_dense=request.return_dense,
                return_sparse=request.return_sparse,
                return_colbert_vecs=request.return_colbert,
            )
        else:
            result = model.encode(
                request.texts,
                batch_size=request.batch_size,
                max_length=request.max_length,
                return_dense=request.return_dense,
                return_sparse=request.return_sparse,
                return_colbert_vecs=request.return_colbert,
            )

        elapsed = time.time() - start

        # 构造响应
        resp = {"processing_time_sec": round(elapsed, 4)}

        # 处理 dense 向量
        dense_vecs = None
        if request.return_dense:
            lst = []
            for vec in result['dense_vecs']:
                if vec.dtype == np.float16:
                    vec = vec.astype(np.float64)
                lst.append(vec.tolist())
            resp["dense_vecs"] = lst 
            dense_vecs = lst

        # 处理稀疏向量
        lexical_weights = None
        if request.return_sparse:
            # sparse 输出是 list[dict[token_id -> weight]]
            # token_id 是 int，weight 是 float，JSON 兼容
            lst = []
            for dic in result['lexical_weights']:
                ddd = dict()
                for k,v in dic.items():
                    if v.dtype == np.float16:
                        v = v.astype(np.float64) 
                    ddd[k] = float(v)
                lst.append(ddd)
            resp["lexical_weights"] = lst 
            lexical_weights = lst

        # 处理 colbert 向量
        colbert_vecs = None
        if request.return_colbert:
            lst = []
            for vec in result['colbert_vecs']:
                if vec.dtype == np.float16:
                    vec = vec.astype(np.float64)
                lst.append(vec.tolist())
            resp["colbert_vecs"] = lst 
            colbert_vecs = lst

        # 构造 EmbedResponse 对象
        embed_response =pgvector_storage.EmbedResponse(
            dense_vecs=dense_vecs,
            lexical_weights=lexical_weights,
            colbert_vecs=colbert_vecs,
            processing_time_sec=resp["processing_time_sec"]
        )
        
        # 将数据存入 pgvector
        try:
            db_manager.insert_embed_response(request.texts, embed_response)
            logger.info(f"Successfully inserted {len(request.texts)} documents into pgvector")
        except Exception as db_e:
            logger.error(f"Failed to insert into pgvector: {str(db_e)}")
            # 数据库插入失败不影响 API 响应

        return resp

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