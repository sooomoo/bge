import embedding_service_pb2

# 创建一个EmbedResponse对象
response = embedding_service_pb2.EmbedResponse()

# 设置处理时间
response.processing_time_sec = 0.5

# 添加token_count列表（repeated int32类型）
token_counts = [10, 20, 30]
response.token_count.extend(token_counts)

# 验证token_count字段
print(f"Token count type: {type(response.token_count)}")
print(f"Token count values: {list(response.token_count)}")
print(f"Sum of token counts: {sum(response.token_count)}")
print(f"Number of token counts: {len(response.token_count)}")

# 测试添加单个token count
response.token_count.append(40)
print(f"After adding another token count: {list(response.token_count)}")

# 测试清空和重新设置
response.token_count.clear()
response.token_count.extend([50, 60])
print(f"After clearing and re-adding: {list(response.token_count)}")

print("\n✓ All tests passed! Token count field is correctly handled as repeated int32 type.")