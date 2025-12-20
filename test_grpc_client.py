import logging
import grpc

# 导入生成的 gRPC 代码
import embedding_service_pb2
import embedding_service_pb2_grpc

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run():
    # 创建 gRPC 通道，增加元数据大小限制
    options = [('grpc.max_metadata_size', 1024 * 1024)]  # 1MB
    with grpc.insecure_channel('localhost:50051', options=options) as channel:
        # 创建客户端存根
        stub = embedding_service_pb2_grpc.EmbeddingServiceStub(channel)
        
        # 构造请求
        request = embedding_service_pb2.EmbedRequest(
            texts=["这是第一个测试文本", "这是第二个测试文本"],
            batch_size=128,
            max_length=8192,
            return_dense=True,
            return_sparse=True,
            return_colbert=True,
            is_query=False
        )
        
        # 发送请求并获取响应
        response = stub.Embed(request)
        
        # 打印响应结果
        logger.info(f"Processing time: {response.processing_time_sec} seconds")
        logger.info(f"Token counts per text: {response.token_count}")
        logger.info(f"Total token count: {sum(response.token_count)}")
        logger.info(f"Number of dense vectors: {len(response.dense_vecs)}")
        logger.info(f"Number of lexical weights: {len(response.lexical_weights)}")
        logger.info(f"Number of colbert vectors: {len(response.colbert_vecs)}")
        
        # 打印向量详细信息
        if response.dense_vecs:
            logger.info(f"First dense vector length: {len(response.dense_vecs[0].values)}")
            logger.info(f"First dense vector sample: {response.dense_vecs[0].values[:5]}")
        
        if response.lexical_weights:
            logger.info(f"First lexical weights size: {len(response.lexical_weights[0].weights)}")
            # 获取前5个权重对
            weights_items = list(response.lexical_weights[0].weights.items())[:5]
            logger.info(f"First lexical weights sample: {weights_items}")
        
        if response.colbert_vecs:
            logger.info(f"First colbert vectors sequence length: {len(response.colbert_vecs[0].vectors)}")
            if response.colbert_vecs[0].vectors:
                logger.info(f"First colbert vector length: {len(response.colbert_vecs[0].vectors[0].values)}")
                logger.info(f"First colbert vector sample: {response.colbert_vecs[0].vectors[0].values[:5]}")

if __name__ == '__main__':
    run()