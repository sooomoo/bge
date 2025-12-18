import os
import psycopg2
from psycopg2.extras import Json
import torch
import numpy as np
from typing import List, Optional, Dict
from FlagEmbedding import BGEM3FlagModel
from pydantic import BaseModel

# ----------------------------
# 配置
# ----------------------------
DATABASE_URL = "postgresql://postgres:abc12345@localhost:5432/dev"
MODEL_NAME = "BAAI/bge-m3"
local_model_path = r"D:\models\bge-m3"

# ----------------------------
# Pydantic 模型（与 main.py 保持一致）
# ----------------------------
class EmbedRequest(BaseModel):
    texts: List[str]
    batch_size: Optional[int] = 128
    max_length: Optional[int] = 8192
    return_dense: Optional[bool] = True
    return_sparse: Optional[bool] = True
    return_colbert: Optional[bool] = True


class EmbedResponse(BaseModel):
    dense_vecs: Optional[List[List[float]]] = None
    lexical_weights: Optional[List[dict]] = None  # {token_id: weight}
    colbert_vecs: Optional[List[List[List[float]]]] = None
    processing_time_sec: float

# ----------------------------
# 数据库连接管理
# ----------------------------
class DatabaseManager:
    def __init__(self, db_url: str):
        self.db_url = db_url
        self.conn = None
        self.cursor = None
        self.connect()
        self.setup_tables()

    def connect(self):
        """建立数据库连接"""
        try:
            self.conn = psycopg2.connect(self.db_url)
            self.cursor = self.conn.cursor()
            print("数据库连接成功")
        except Exception as e:
            print(f"数据库连接失败: {e}")
            raise

    def setup_tables(self):
        """创建必要的表和扩展"""
        try:
            # 启用 pgvector 扩展
            self.cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            # 创建主表：存储文本和其对应的向量
            self.cursor.execute("""
                CREATE TABLE IF NOT EXISTS embedded_documents (
                    id SERIAL PRIMARY KEY,
                    text TEXT NOT NULL,
                    dense_vector vector(1024),
                    lexical_weights JSONB,
                    processing_time FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            
            # 创建 colbert 向量表（一对多关系）
            self.cursor.execute("""
                CREATE TABLE IF NOT EXISTS colbert_vectors (
                    id SERIAL PRIMARY KEY,
                    document_id INTEGER REFERENCES embedded_documents(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    vector vector(1024) NOT NULL
                );
            """)
            
            # 创建索引（可选）
            self.cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_embedded_documents_dense_vector 
                ON embedded_documents 
                USING ivfflat (dense_vector vector_cosine_ops) 
                WITH (lists = 100);
            """)
            
            self.conn.commit()
            print("表结构创建/验证成功")
        except Exception as e:
            print(f"表结构创建失败: {e}")
            self.conn.rollback()
            raise

    def insert_embed_response(self, texts: List[str], embed_response: EmbedResponse):
        """将 EmbedResponse 数据插入数据库"""
        try:
            for i, text in enumerate(texts):
                # 插入主表数据
                dense_vector = None
                if embed_response.dense_vecs and i < len(embed_response.dense_vecs):
                    dense_vector = embed_response.dense_vecs[i]
                
                lexical_weights = None
                if embed_response.lexical_weights and i < len(embed_response.lexical_weights):
                    lexical_weights = embed_response.lexical_weights[i]
                
                self.cursor.execute(
                    """
                    INSERT INTO embedded_documents (text, dense_vector, lexical_weights, processing_time)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (text, dense_vector, Json(lexical_weights), embed_response.processing_time_sec)
                )
                
                document_id = self.cursor.fetchone()[0]
                
                # 插入 colbert 向量（如果有）
                if embed_response.colbert_vecs and i < len(embed_response.colbert_vecs):
                    for j, colbert_vector in enumerate(embed_response.colbert_vecs[i]):
                        self.cursor.execute(
                            """
                            INSERT INTO colbert_vectors (document_id, position, vector)
                            VALUES (%s, %s, %s);
                            """,
                            (document_id, j, colbert_vector)
                        )
            
            self.conn.commit()
            print(f"成功插入 {len(texts)} 条记录")
            return True
        except Exception as e:
            print(f"数据插入失败: {e}")
            self.conn.rollback()
            raise

    def close(self):
        """关闭数据库连接"""
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()
        print("数据库连接已关闭")

# ----------------------------
# 示例：如何使用
# ----------------------------
def main():
    # 初始化数据库管理器
    db_manager = DatabaseManager(DATABASE_URL)
    
    try:
        # 加载模型（与 main.py 相同）
        device = "cuda" if torch.cuda.is_available() else "cpu"
        use_fp16 = True if device == "cuda" else False
        
        print(f"Loading model '{local_model_path}' on device: {device}")
        model = BGEM3FlagModel(local_model_path, trust_remote_code=True, use_fp16=use_fp16, device=device)
        
        # 示例文本
        texts = ["这是一个测试文本", "另一个测试文本"]
        
        # 生成嵌入
        print("生成文本嵌入...")
        result = model.encode(
            texts,
            batch_size=128,
            max_length=8192,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=True,
        )
        
        # 构造 EmbedResponse
        embed_response = EmbedResponse(
            dense_vecs=[vec.tolist() for vec in result['dense_vecs']],
            lexical_weights=result['lexical_weights'],
            colbert_vecs=[vec.tolist() for vec in result['colbert_vecs']],
            processing_time_sec=1.0
        )
        
        # 存入数据库
        print("将嵌入数据存入 pgvector...")
        db_manager.insert_embed_response(texts, embed_response)
        
        print("完成！")
        
    finally:
        db_manager.close()

if __name__ == "__main__":
    main()
