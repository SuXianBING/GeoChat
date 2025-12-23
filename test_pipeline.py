import torch
from PIL import Image
from geochat.model.builder import load_pretrained_model
from geochat.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from geochat.mm_utils import tokenizer_image_token, get_model_name_from_path, process_images

# ================= 配置区 =================
MODEL_PATH = "/root/workspace/geochat-7B"  # 请确认你的模型路径
IMAGE_FILE = "test_dummy.jpg"              # 我们会生成一个假图片，不用担心路径
# =========================================

def setup_dummy_image():
    # 生成一个纯黑色的 336x336 测试图片
    img = Image.new('RGB', (33504, 336), color='black')
    img.save(IMAGE_FILE)
    return img

def test_full_pipeline():
    # 1. 准备环境
    print("\n" + "="*40)
    print("1. 正在加载 GeoChat 模型...")
    print("="*40)
    
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        MODEL_PATH, 
        model_base=None, 
        model_name="geochat-7b", 
        load_4bit=True
    )
    # ================= 必须加这一段 =================
    # 强制把模具大小改成 504
    print(f"修改前 Processor 大小: {image_processor.crop_size}")
    
    # 针对不同版本的 transformers，这两种写法最好都加上
    if hasattr(image_processor, 'crop_size'):
        image_processor.crop_size = {'height': 504, 'width': 504}
    if hasattr(image_processor, 'size'):
        image_processor.size = {'shortest_edge': 504}
        
    print(f"修改后 Processor 大小: {image_processor.crop_size}")

    # 【关键检查】验证 tokenizer 是否绑上去了
    if hasattr(model, 'tokenizer') and model.tokenizer is not None:
        print("✅ 检测到 model.tokenizer 已成功绑定！")
    else:
        print("❌ 警告：model.tokenizer 未绑定，意图预测功能将无法工作！")
        print("   请检查 builder.py 是否添加了 'model.tokenizer = tokenizer'")
        return

    # 2. 准备测试数据
    image = setup_dummy_image()
    image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()
    
    # 定义三个测试用例，覆盖不同意图
    test_cases = [
        ("Detect all the airplanes in this image.", "期望: Detect -> 强锐化"),
        ("What is the color of the building?", "期望: VQA -> 轻微增强"),
        ("Classify the scene into 'airport' or 'stadium'.", "期望: Classify -> 无操作")
    ]

    print("\n" + "="*40)
    print("2. 开始 Pipeline 路由测试")
    print("="*40)

    for instruction, expect in test_cases:
        print(f"\n>>> 测试指令: {instruction}")
        print(f"    ({expect})")
        
        # 3. 构造 GeoChat 标准输入格式
        # GeoChat/LLaVA 期望的格式通常是: <image>\nUSER: ...
        qs = DEFAULT_IMAGE_TOKEN + "\n" + instruction
        
        # 编码
        input_ids = tokenizer_image_token(qs, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        
        # 4. 触发 Forward (使用 generate 是最真实的测试)
        # 我们只生成 1 个 token 就够了，重点是看控制台的 Log
        print("    [正在执行 Forward Pass...]")
        with torch.no_grad():
            try:
                model.generate(
                    input_ids,
                    images=image_tensor,
                    max_new_tokens=1,
                    do_sample=False
                )
            except Exception as e:
                # ============== 修改这里 ==============
                import traceback
                print(f"\n[!!!] 发生错误: {e}")
                traceback.print_exc() # 打印完整的错误路径
                # =====================================
        
        print("    --- 单次测试结束 ---")

if __name__ == "__main__":
    test_full_pipeline()