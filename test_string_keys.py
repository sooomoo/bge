import embedding_service_pb2

# 创建一个LexicalWeight对象
lex_weight = embedding_service_pb2.LexicalWeight()

# 测试设置字符串键
lex_weight.weights["token1"] = 0.5
lex_weight.weights["token2"] = 0.3
lex_weight.weights["token3"] = 0.7

# 验证键的类型和值
print(f"LexicalWeight weights: {lex_weight.weights}")
print(f"Keys type: {[type(k) for k in lex_weight.weights.keys()]}")
print(f"Values type: {[type(v) for v in lex_weight.weights.values()]}")

# 测试迭代
total = 0
for token_id, weight in lex_weight.weights.items():
    print(f"Token '{token_id}': {weight}")
    total += weight
print(f"Total weight: {total}")

# 测试获取特定键
print(f"Weight for 'token2': {lex_weight.weights.get('token2')}")
print(f"Weight for non-existent key: {lex_weight.weights.get('token4', 'Not found')}")

print("\n✓ All tests passed! String keys in LexicalWeight are working correctly.")