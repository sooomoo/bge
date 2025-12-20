import os
import torch
import logging
import warnings
import time
import numpy as np
from concurrent import futures
import grpc

# 导入生成的 gRPC 代码
import embedding_service_pb2
import embedding_service_pb2_grpc

# 导入 BGE-M3 模型
from FlagEmbedding import BGEM3FlagModel
from transformers import AutoTokenizer

# 忽略特定的 tokenizer 警告
warnings.filterwarnings("ignore", message="You're using a XLMRobertaTokenizerFast tokenizer.*")

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 模型配置
MODEL_NAME = "BAAI/bge-m3"
local_model_path = r"D:\models\bge-m3"  # Windows 示例
if not os.path.exists(local_model_path):
    raise RuntimeError(f"Local model path not found: {local_model_path}")

# 根据是否有 GPU 自动选择设备
device = "cuda" if torch.cuda.is_available() else "cpu"
use_fp16 = True if device == "cuda" else False

# 加载模型（启动时一次性加载）
logger.info(f"Loading model '{local_model_path}' on device: {device}")
model = BGEM3FlagModel(local_model_path, trust_remote_code=True, use_fp16=use_fp16, device=device)

# 如果支持，使用 Torch.compile 加速模型 (PyTorch 2.0+)
if hasattr(torch, 'compile') and device == "cuda":
    logger.info("Enabling Torch.compile optimization")
    try:
        # 编译模型以提高性能
        model.model = torch.compile(model.model, mode="max-autotune")
    except Exception as e:
        logger.warning(f"Torch.compile failed: {e}, continuing without compilation")

tokenizer = AutoTokenizer.from_pretrained(local_model_path)

# 实现 gRPC 服务类
class EmbeddingServiceServicer(embedding_service_pb2_grpc.EmbeddingServiceServicer):
    def Embed(self, request, context):
        if not request.texts:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("Text list is empty.")
            return embedding_service_pb2.EmbedResponse()

        # 检查 token 数量
        for i, text in enumerate(request.texts):
            try:
                token_count = len(tokenizer.encode(text, add_special_tokens=True))
                if token_count > 8192:
                    logger.warning(f"Text {i} has {token_count} tokens (>8192)! May be truncated.")
                else:
                    logger.info(f"Text {i} has {token_count} tokens.")
                start = time.time()
                result = None

                # 根据 is_query 选择不同的编码方法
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
                response = embedding_service_pb2.EmbedResponse()
                response.processing_time_sec = round(elapsed, 4)

                # 处理 dense 向量
                dense_vecs = None
                if request.return_dense:
                    dense_vecs = []
                    for vec in result['dense_vecs']:
                        if vec.dtype == np.float16:
                            vec = vec.astype(np.float64)
                        float_vector = embedding_service_pb2.FloatVector()
                        float_vector.values.extend(vec.tolist())
                        response.dense_vecs.append(float_vector)
                        dense_vecs.append(vec.tolist())

                # 处理稀疏向量
                lexical_weights = None
                if request.return_sparse:
                    lexical_weights = []
                    for dic in result['lexical_weights']:
                        ddd = dict()
                        for k, v in dic.items():
                            if v.dtype == np.float16:
                                v = v.astype(np.float64)
                            ddd[k] = float(v)
                        lexical_weight = embedding_service_pb2.LexicalWeight()
                        lexical_weight.weights.update(ddd)
                        response.lexical_weights.append(lexical_weight)
                        lexical_weights.append(ddd)

                # 处理 colbert 向量
                colbert_vecs = None
                if request.return_colbert:
                    colbert_vecs = []
                    for vec_seq in result['colbert_vecs']:
                        if vec_seq.dtype == np.float16:
                            vec_seq = vec_seq.astype(np.float64)
                        colbert_vector = embedding_service_pb2.ColbertVector()
                        for vec in vec_seq:
                            float_vector = embedding_service_pb2.FloatVector()
                            float_vector.values.extend(vec.tolist())
                            colbert_vector.vectors.append(float_vector)
                        response.colbert_vecs.append(colbert_vector)
                        colbert_vecs.append(vec_seq.tolist())

                return response
            except Exception as e:
                logger.error(f"Embedding error: {str(e)}")
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(f"Embedding error: {str(e)}")
                return embedding_service_pb2.EmbedResponse()

# 启动 gRPC 服务器
def serve():
    # 根据 CPU 核心数和 GPU 性能优化线程池大小
    import multiprocessing
    cpu_cores = multiprocessing.cpu_count()
    # GPU 密集型任务，线程数不应超过 CPU 核心数的 2 倍
    optimal_workers = min(cpu_cores, 16)
    # 创建 gRPC 服务器
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=optimal_workers))
    
    # 注册服务
    embedding_service_pb2_grpc.add_EmbeddingServiceServicer_to_server(EmbeddingServiceServicer(), server)
    
    # 监听端口
    port = "50051"
    server.add_insecure_port(f"[::]:{port}")
    
    # 启动服务器
    server.start()
    logger.info(f"gRPC server started on port {port}")
    
    # 保持服务器运行
    server.wait_for_termination()

if __name__ == "__main__":
    serve()