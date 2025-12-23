import numpy as np
from collections import Counter

# 1. 加载标签数据
try:
    y = np.load("y_intent_labels.npy")
    print(f"总样本数: {len(y)}")
except FileNotFoundError:
    print("错误：未找到 y_intent_labels.npy 文件，请确认文件名。")
    exit()

# 2. 统计各类别数量
counts = Counter(y)
total = len(y)

# 3. 映射任务名称
label_map = {
    0: "0 - Classify",
    1: "1 - Detect",
    2: "2 - Caption",
    3: "3 - VQA"
}

print("\n" + "="*30)
print(f"{'任务类别':<15} | {'样本数量':<10} | {'占比':<10}")
print("-" * 30)

# 计算类别权重（用于平衡 Loss）
weights = {}
for label_id in sorted(label_map.keys()):
    count = counts.get(label_id, 0)
    percentage = (count / total) * 100
    print(f"{label_map[label_id]:<15} | {count:<10} | {percentage:>6.2f}%")
    
    # 计算权重公式: max_count / current_count
    if count > 0:
        weights[label_id] = 1.0 / (count / total) # 简单的逆频率加权
    else:
        weights[label_id] = 0.0

print("="*30)

# 4. 生成格式化的 PyTorch 权重张量
weight_list = [weights.get(i, 1.0) for i in range(4)]
# 归一化，防止 Loss 过大
norm_weights = [round(w / sum(weight_list) * 4, 4) for w in weight_list]

print(f"\n建议在 CrossEntropyLoss 中使用的权重张量 (Class Weights):")
print(f"torch.tensor({norm_weights}, dtype=torch.float32)")