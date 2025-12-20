import logging
from concurrent import futures
import grpc

# 导入生成的 gRPC 代码
import embedding_service_pb2
import embedding_service_pb2_grpc
import ai

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 实现 gRPC 服务类
class EmbeddingServiceServicer(embedding_service_pb2_grpc.EmbeddingServiceServicer):
    def Embed(self, request, context):
        if not request or not request.texts:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("Text list is empty.")
            return embedding_service_pb2.EmbedResponse()

        # request.texts = list(request.texts)
        
        try:
            resp = ai.embed(request) 
            response = embedding_service_pb2.EmbedResponse()
            response.processing_time_sec = resp.processing_time_sec
            response.token_count = resp.token_count
            response.dense_vecs.append(resp.dense_vecs)
            response.lexical_weights.append(resp.lexical_weights)
            response.colbert_vecs.append(resp.colbert_vecs)
            return response
        except Exception as e:
            logger.error(f"Embedding error: {str(e)}")
            import traceback
            logger.error(f"Error traceback: {traceback.format_exc()}")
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