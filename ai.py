
# main.py
import logging
import os
import time
from typing import List, Optional
import warnings

from FlagEmbedding import BGEM3FlagModel
from FlagEmbedding import BGEM3FlagModel
from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer

# 日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 忽略特定的 tokenizer 警告
warnings.filterwarnings("ignore", message="You're using a XLMRobertaTokenizerFast tokenizer.*")

logger.info("PyTorch version: %s", torch.__version__)
logger.info("CUDA available: %s", torch.cuda.is_available())
logger.info("CUDA version: %s", torch.version.cuda)
logger.info("GPU count: %d", torch.cuda.device_count())
if torch.cuda.is_available():
    logger.info("Current GPU: %s", torch.cuda.get_device_name(0))
 
# ----------------------------
# 配置
# ----------------------------
MODEL_NAME = "BAAI/bge-m3"
local_model_path = r"D:\models\bge-m3"  # Windows 示例
if not os.path.exists(local_model_path):
    raise RuntimeError(f"Local model path not found: {local_model_path}")

tokenizer = AutoTokenizer.from_pretrained(local_model_path)


 # 根据是否有 GPU 自动选择设备
device = "cuda" if torch.cuda.is_available() else "cpu"
use_fp16 = True if device == "cuda" else False
# ----------------------------
# 加载模型（启动时一次性加载）
# ----------------------------
logger.info(f"Loading model '{local_model_path}' on device: {device}")
model = BGEM3FlagModel(local_model_path, trust_remote_code=True, use_fp16=use_fp16, device=device)
# # 如果支持，使用 Torch.compile 加速模型 (PyTorch 2.0+)
# if hasattr(torch, 'compile') and device == "cuda":
#     logger.info("Enabling Torch.compile optimization")
#     try:
#         # 编译模型以提高性能
#         model.model = torch.compile(model.model, mode="max-autotune")
#     except Exception as e:
#         logger.warning(f"Torch.compile failed: {e}, continuing without compilation")

# 检查模型类型
logger.info("Model type: %s", type(model).__name__)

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
    token_count: Optional[List[float]] = None
    processing_time_sec: float


def embed(request: EmbedRequest):
    '''
    嵌入文本
    Args:
        request: EmbedRequest, 包含文本列表、批量大小、最大长度、是否返回密集向量、是否返回稀疏向量、是否返回 ColBERT 向量、是否为查询
    Returns:
        EmbedResponse, 包含密集向量、词重、ColBERT 向量、处理时间
    Exceptions:
        HTTPException: 400 -> 文本列表为空
    '''
    if not request or not request.texts:
        raise HTTPException(status_code=400, detail="Text list is empty.")

    token_counts = list[int]()
    for i, text in enumerate(request.texts):
        token_count = len(tokenizer.encode(text, add_special_tokens=True))
        token_counts.append(token_count)
        if token_count > 8192:
            logger.warning(f"Text {i} has {token_count} tokens (>8192)! May be truncated.")
        else:
            logger.info(f"Text {i} has {token_count} tokens.")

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
            batch_size=request.batch_size if request.batch_size > 0 else 128,
            max_length=request.max_length if request.max_length > 0 else 8192,
            return_dense=request.return_dense,
            return_sparse=request.return_sparse,
            return_colbert_vecs=request.return_colbert,
        )
    else:
        result = model.encode(
            request.texts,
            batch_size=request.batch_size if request.batch_size > 0 else 128,
            max_length=request.max_length if request.max_length > 0 else 8192,
            return_dense=request.return_dense,
            return_sparse=request.return_sparse,
            return_colbert_vecs=request.return_colbert,
        )   
    elapsed = time.time() - start
    # 构造响应
    resp = EmbedResponse(
        processing_time_sec=round(elapsed, 4),
        token_count=token_counts
    )

        # 处理 dense 向量
    if request.return_dense:
        lst = []
        for vec in result['dense_vecs']:
            if vec.dtype == np.float16:
                vec = vec.astype(np.float64)
            lst.append(vec.tolist())
        resp.dense_vecs = lst 

        # 处理稀疏向量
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
        resp.lexical_weights = lst 

        # 处理 colbert 向量
    if request.return_colbert:
        lst = []
        for vec in result['colbert_vecs']:
            if vec.dtype == np.float16:
                vec = vec.astype(np.float64)
            lst.append(vec.tolist())
        resp.colbert_vecs = lst 
 
    return resp
