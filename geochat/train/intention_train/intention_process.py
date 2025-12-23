import json
import asyncio
import os
from tqdm.asyncio import tqdm
from zai import ZhipuAiClient

# ================= 配置区 =================
API_KEY = "d66ce6364be64433aba1076d901399c5.wUVc7XTVqtSfzg19"
INPUT_FILE = "/root/workspace/GeoChat_Instruct.json"
OUTPUT_FILE = "geochat_data_with_labels.json"
TEMP_FILE = "label_progress.jsonl"
MODEL_NAME = "glm-z1-air"
CONCURRENT_LIMIT = 30   # 智谱建议并发不要太高

# =========================================

SYSTEM_PROMPT = """你是一个遥感多模态任务意图识别专家。
请判断用户输入属于以下哪一种任务，只返回一个数字（不要返回其他内容）：

0 - Classify（场景/整体类别分类）
1 - Detect（目标检测、定位、找物体）
2 - Caption（图像整体描述）
3 - VQA（针对图像的具体问题）"""

semaphore = asyncio.Semaphore(CONCURRENT_LIMIT)

def parse_label(text: str):
    """稳健提取 0-3"""
    for ch in text:
        if ch in "0123":
            return int(ch)
    return None

def call_zhipu_sync(text: str):
    """同步调用智谱 SDK，每次创建独立 client 避免线程安全问题"""
    client = ZhipuAiClient(api_key=API_KEY)
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text}
        ],
        temperature=0.0
    )
    return resp.choices[0].message.content.strip()

async def get_intent_label(text, entry_id):
    async with semaphore:
        for attempt in range(3):
            try:
                # ⭐ 同步 SDK 丢到线程池 + 超时包装
                content = await asyncio.to_thread(call_zhipu_sync, text)
        
                
                label = parse_label(content)
                if label is None:
                    raise ValueError(f"无法解析标签: {content}")

                print(f"[OK] {entry_id} -> {label}")
                return entry_id, label

            except Exception as e:
                print(f"[WARN] {entry_id} 尝试 {attempt+1} 失败: {e}")
                await asyncio.sleep(1)

        # 重试 3 次都失败，返回 None
        return entry_id, None


def merge_labels_keep_only_labeled(input_json_file, temp_jsonl_file, output_file):
    """
    按 ID 将临时标注文件中的标注合并到原始 JSON，只保留已标注的条目。
    """
    # 1. 读取原始数据
    with open(input_json_file, "r", encoding="utf-8") as f:
        full_data = json.load(f)

    # 2. 读取临时标注文件
    processed_map = {}
    with open(temp_jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("intent_label") is not None:
                processed_map[item["id"]] = item["intent_label"]

    print(f"找到 {len(processed_map)} 条有效标注")

    # 3. 合并标注，只保留有标注的条目
    merged_data = []
    for item in full_data:
        if item["id"] in processed_map:
            item["intent_label"] = processed_map[item["id"]]
            merged_data.append(item)

    print(f"✅ 合并完成，保留 {len(merged_data)} 条已标注数据")

    # 4. 写入输出文件
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, indent=4, ensure_ascii=False)

    print(f"✅ 已生成合并文件: {output_file}")





async def main():
    # 1. 加载数据
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        full_data = json.load(f)

    # 2. 断点续传
    done_ids = set()
    if os.path.exists(TEMP_FILE):
        with open(TEMP_FILE, "r", encoding="utf-8") as f:
            for line in f:
                done_ids.add(json.loads(line)["id"])

    print(f"总数: {len(full_data)} | 已完成: {len(done_ids)} | 剩余: {len(full_data)-len(done_ids)}")

    to_do = [item for item in full_data if item["id"] not in done_ids]
    if not to_do:
        print("所有数据已完成标注")
        return

    # 3. 创建并发任务
    tasks = []
    for item in to_do:
        human_input = item["conversations"][0]["value"].replace("<image>\n", "").strip()
        tasks.append(get_intent_label(human_input, item["id"]))

    # 4. 来一个写一个（失败也写，用 None 占位）
    with open(TEMP_FILE, "a", encoding="utf-8") as temp_f:
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="意图标注"):
            entry_id, label = await coro
            temp_f.write(
                json.dumps({
                    "id": entry_id,
                    "intent_label": label,
                    "model": MODEL_NAME
                }, ensure_ascii=False) + "\n"
            )
            temp_f.flush()

    # 5. 合并最终结果
    processed_map = {}
    with open(TEMP_FILE, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            processed_map[item["id"]] = item["intent_label"]

    final_output = []
    for item in full_data:
        if item["id"] in processed_map:
            item["intent_label"] = processed_map[item["id"]]
            final_output.append(item)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=4, ensure_ascii=False)

    print(f"✅ 标注完成，已保存到 {OUTPUT_FILE}")

if __name__ == "__main__":
    merge_labels_keep_only_labeled(INPUT_FILE, TEMP_FILE, OUTPUT_FILE)