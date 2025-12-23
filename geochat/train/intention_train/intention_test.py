import torch
import torch.nn.functional as F
from geochat.model.builder import load_pretrained_model

# ================= 配置区 =================
MODEL_PATH = "/root/workspace/geochat-7B"
# =========================================

def debug_intent():
    print("1. 加载模型...")
    tokenizer, model, _, _ = load_pretrained_model(MODEL_PATH, None, "geochat-7B", load_4bit=True)
    model.eval()

    # 打印关键 Token 的 ID，方便对照
    print("\n[Token ID 检查]")
    check_tokens = ["A", " A", "B", " B", "Option", "Answer"]
    for t in check_tokens:
        ids = tokenizer.encode(t, add_special_tokens=False)
        print(f"Token '{t}' -> IDs: {ids}")

    # 这里放几个你觉得“不对”的测试用例
    test_cases = [
        # 你的那个出错的例子放这里
        "Describe the scene in the image in detail",
        "How many ships can be seen in the harbor?"
    ]

    print("\n" + "="*50)
    print("开始深度调试 (Top-10 Logits 分析)")
    print("="*50)

    for text in test_cases:
        print(f"\n>>> 测试指令: {text}")

        # ---------------------------------------------------------
        # 实验 A: 裸 Prompt (之前用的)
        # ---------------------------------------------------------
        raw_prompt = (
            f"Instruction: {text}\n"
            "Identify the task type (Classification/Detection/Captioning/VQA).\n"
            "Options:\n"
            "A. Classification\n"
            "B. Detection\n"
            "C. Captioning\n"
            "D. VQA (Specific Questions about Images)\n"
            "Answer:" # 注意这里结尾没有空格
        )
        
        # ---------------------------------------------------------
        # 实验 B: 对话格式 Prompt (GeoChat 可能更喜欢这个)
        # ---------------------------------------------------------
        # GeoChat/Vicuna 的标准格式通常是 USER: ... ASSISTANT: ...
        chat_prompt = (
            f"A chat between a curious user and an artificial intelligence assistant.\n"
            f"USER: Instruction: {text}\n"
            "What type of task is this? Choose from:\n"
            "A. Classification\n"
            "B. Detection\n"
            "C. Captioning\n"
            "D. VQA (Specific Questions about Images)\nn"
            "Answer with just the letter.\n"
            "ASSISTANT: The answer is" # 引导它说 A/B/C/D
        )

        # 我们对比两种 Prompt 的效果
        for p_name, p_text in [("裸 Prompt", raw_prompt), ("对话 Prompt", chat_prompt)]:
            print(f"\n--- [{p_name}] ---")
            input_ids = tokenizer(p_text, return_tensors="pt").input_ids.to(model.device)

            with torch.no_grad():
                outputs = model(input_ids)
                # 获取最后一个 Token 的 Logits
                logits = outputs.logits[0, -1, :]
            
            # 转概率
            probs = F.softmax(logits, dim=0)

            # 【核心】获取概率最高的 10 个词
            top_k_probs, top_k_ids = torch.topk(probs, 10)

            print(f"模型预测的 Top-10 词汇:")
            for i in range(10):
                tid = top_k_ids[i].item()
                tprob = top_k_probs[i].item()
                tstr = tokenizer.decode([tid]) # 解码回文本
                print(f"  Rank {i+1}: '{tstr}' (ID: {tid}) | 概率: {tprob:.2%}")

            # 看看命中了哪个选项
            # 注意：我们需要同时检查带空格和不带空格的版本
            target_map = {
                "A": ["A", " A"], 
                "B": ["B", " B"], 
                "C": ["C", " C"], 
                "D": ["D", " D"]
            }
            
            print("  [选项命中情况]")
            for opt, variants in target_map.items():
                total_prob = 0
                debug_str = []
                for v in variants:
                    # 找到这个变体的 ID
                    vid = tokenizer.encode(v, add_special_tokens=False)[-1]
                    p = probs[vid].item()
                    total_prob += p
                    debug_str.append(f"'{v}':{p:.2%}")
                print(f"    选项 {opt}: 总概率 {total_prob:.2%} ({', '.join(debug_str)})")

if __name__ == "__main__":
    debug_intent()