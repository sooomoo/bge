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

        try:
            # 将gRPC请求转换为ai.embed函数能够处理的格式
            ai_request = ai.EmbedRequest(
                texts=request.texts,
                batch_size=request.batch_size,
                max_length=request.max_length,
                return_dense=request.return_dense,
                return_sparse=request.return_sparse,
                return_colbert=request.return_colbert,
                is_query=request.is_query
            )
            resp = ai.embed(ai_request)
            
            response = embedding_service_pb2.EmbedResponse()
            response.processing_time_sec = resp.processing_time_sec
            response.token_count.extend(resp.token_count)
            
            # 处理dense_vecs
            if resp.dense_vecs:
                for vec in resp.dense_vecs:
                    float_vec = embedding_service_pb2.FloatVector()
                    float_vec.values.extend(vec)
                    response.dense_vecs.append(float_vec)
            
            # 处理lexical_weights
            if resp.lexical_weights:
                for weights_dict in resp.lexical_weights:
                    lex_weight = embedding_service_pb2.LexicalWeight()
                    for token_id, weight in weights_dict.items():
                        lex_weight.weights[str(token_id)] = weight
                    response.lexical_weights.append(lex_weight)
            
            # 处理colbert_vecs
            if resp.colbert_vecs:
                for vec_list in resp.colbert_vecs:
                    colbert_vec = embedding_service_pb2.ColbertVector()
                    for vec in vec_list:
                        float_vec = embedding_service_pb2.FloatVector()
                        float_vec.values.extend(vec)
                        colbert_vec.vectors.append(float_vec)
                    response.colbert_vecs.append(colbert_vec)
            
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
    # 创建 gRPC 服务器，增加元数据大小限制
    options = [('grpc.max_metadata_size', 1024 * 1024)]  # 1MB
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=optimal_workers), options=options)
    
    # 注册服务
    embedding_service_pb2_grpc.add_EmbeddingServiceServicer_to_server(EmbeddingServiceServicer(), server)
    
    # 监听端口
    port = "50051"
    server.add_insecure_port(f"0.0.0.0:{port}")
    
    # 启动服务器
    server.start()
    logger.info(f"gRPC server started on port {port}")
    
    # 保持服务器运行
    server.wait_for_termination()

if __name__ == "__main__":
    serve()