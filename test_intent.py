import torch
from geochat.model.builder import load_pretrained_model
from geochat.mm_utils import tokenizer_image_token, infer_intent_and_add_token
from geochat.constants import IMAGE_TOKEN_INDEX
from geochat.mm_utils import  get_model_name_from_path

# 1. 配置模型路径
model_path = "/root/workspace/geochat-7B" # 换成你实际的路径
model_name = get_model_name_from_path(model_path)
# 2. 加载模型和 Tokenizer
print("正在加载模型进行测试...")
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path, 
    model_base=None, 
    model_name= model_name,
    load_4bit=True,
)

# 3. 验证 Token ID 是否注册成功
task_tokens = ["<task_classify>", "<task_detect>", "<task_vqa>", "<task_caption>"]
print("\n--- Token ID 验证 ---")
for token in task_tokens:
    t_id = tokenizer.convert_tokens_to_ids(token)
    print(f"Token: {token:15} | 内部 ID: {t_id}")

# 4. 模拟一次完整的数据流转测试
print("\n--- 意图识别与特征增强流转测试 ---")
user_prompts = [
    "Where are the airplanes?",        # 预期：Detect
    "What is the type of this scene?",  # 预期：Classify
]

for p in user_prompts:
    # A. 模拟 mm_utils 里的自动意图注入
    enhanced_p = infer_intent_and_add_token(p)
    print(f"\n原始输入: {p}")
    print(f"注入后:   {enhanced_p}")
    
    # B. 转换为 input_ids
    input_ids = tokenizer_image_token(enhanced_p, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
    
    # C. 模拟图片输入 (随机创建一个张量代表图片)
    images = torch.randn(1, 3, 504, 504).half().cuda()
    
    # D. 调用 prepare_inputs_labels_for_multimodal
    # 此时，如果你在 geochat_arch.py 里写了 print，这里就会打印出来！
    print("正在推送到模型架构层...")
    with torch.no_grad():
        (
            _, 
            attention_mask, 
            _, 
            inputs_embeds, 
            _
        ) = model.prepare_inputs_labels_for_multimodal(
            input_ids, 
            None, 
            None, 
            None, 
            images
        )
    print("流转成功！")