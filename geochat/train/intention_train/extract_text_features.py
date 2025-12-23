import torch
import json
import numpy as np
from tqdm import tqdm
from geochat.model.builder import load_pretrained_model
from geochat.mm_utils import tokenizer_image_token, infer_intent_and_add_token
from geochat.mm_utils import  get_model_name_from_path

# 配置
model_path = "/root/workspace/geochat-7B" # 你的模型路径
input_json = "geochat_data_with_labels.json"

# 1. 加载模型（只需加载 Embedding 层即可，加载 4-bit 节省显存）
tokenizer, model, _, _ = load_pretrained_model(model_path, None, "geochat-7b", load_4bit=True)

with open(input_json, "r") as f:
    data = json.load(f)

features = []
labels = []

print("开始提取 30 万条数据的语义特征...")
model.eval()
with torch.no_grad():
    for entry in tqdm(data):
        # 提取 Human 文本并清理
        text = entry['conversations'][0]['value'].replace("<image>\n", "").strip()
        label = entry['intent_label']
        
        # 获得 Input IDs
        input_ids = tokenizer(text, return_tensors="pt").input_ids.cuda()
        
        # 核心：通过模型的 embed_tokens 层获取 4096 维向量
        # 注意：我们取所有 token 向量的平均值（Mean Pooling）作为句子的整体表示
        hidden_states = model.get_model().embed_tokens(input_ids) # [1, seq_len, 4096]
        # 原来的（平均值，效果差）：
        # sentence_vec = hidden_states.mean(dim=1)

        # 修改后（取最后一个有效token，效果好）：
        # 注意：sequence_length 维度在第 1 维
        # 我们取 -1 代表最后一个时间步
        sentence_vec = hidden_states[:, -1, :].cpu().numpy().astype(np.float16)
        
        features.append(sentence_vec)
        labels.append(label)

# 2. 保存结果（30万条 * 4096维 * float16 大约 2.4GB）
np.save("x_text_features.npy", np.vstack(features))
np.save("y_intent_labels.npy", np.array(labels))
print("特征提取完成！文件已保存。")