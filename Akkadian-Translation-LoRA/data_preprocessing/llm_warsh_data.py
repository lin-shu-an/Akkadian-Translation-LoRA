import pandas as pd
import json
import csv
import os
import time
import requests
import urllib3
import threading
import re
from itertools import cycle
from concurrent.futures import ThreadPoolExecutor

# 禁用安全警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ================= 核心配置 =================
# 填入你所有的 API Key (已根据你提供的列表填入)
API_KEYS = [
    # 此处放入deepseek的api，支持高达10个api进行并发，我采用了华为云套餐的api进行训练，其他模型可以查看调用方法之后再修改
]


BASE_URL = "https://api.modelarts-maas.com/v2"
URL = f"{BASE_URL.rstrip('/')}/chat/completions"
MODEL_NAME = "deepseek-v3.2"

#注意，此处需要手动修改文件和文件位置，本代码的akkadian_true.csv是手动筛选了有阿卡德语语料的出版之后的处理
#
INPUT_FILE = 'akkadian_true.csv'
OUTPUT_FILE = 'akkadian_parallel_corpus_final.csv'
CHECKPOINT_FILE = 'processed_pages.txt'

# --- 性能微调 ---
# 10 个 Key 建议开启 10-20 个并发，取决于你的网络和云端限制
MAX_WORKERS = len(API_KEYS) * 2 
TOTAL_PAGES_TO_RUN = 10000
TEMPERATURE = 0.1
MAX_TOKENS = 4096
REQUEST_TIMEOUT = 120

# 全局变量与锁
shutdown_event = threading.Event()
file_lock = threading.Lock()
counter_lock = threading.Lock()
key_lock = threading.Lock()
global_id_counter = 0

# API Key 循环器：自动负载均衡
key_pool = cycle(API_KEYS)

def get_api_key():
    with key_lock:
        return next(key_pool)

def heavy_clean(text):
    """【核心修正】暴力清除所有换行符、回车符和多余空格，确保 CSV 单行对齐"""
    if not text:
        return ""
    text = str(text)
    # 替换字面意思上的 "\\n" (DeepSeek 偶尔会输出这种字符串)
    text = text.replace('\\n', ' ')
    # 匹配并替换真正的换行符 \r 和 \n
    text = re.sub(r'[\r\n]+', ' ', text)
    # 将多个连续空格合并为一个
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()

def build_prompt(page_content):
    """提取阿卡德-英语平行语料：t=标准阿卡德语, e=英语, o=保留OCR噪音去索引的原始数据"""
    return f"""Role: Old Assyrian (OA) Assyriologist. Extract parallel Akkadian-English pairs into strictly formatted JSON: {{"data":[{{"t": "Cleaned", "e": "English", "o": "DirtyRaw"}}]}}

FIELD RULES:
- 't' (Cleaned Akkadian): CDLI/ORACC standard. Fix OCR (e.g., s""->ša, s,->ṣ). Use Unicode subscripts. Keep Sumerograms UPPERCASE. Keep brackets [ ] but NEVER hallucinate missing text.
- 'e' (English translation): Must semantically anchor to 't' (e.g., KÙ.BABBAR=silver). Discard entire pair if meanings mismatch.
- 'o' (Raw Source): Preserve dialect, OCR noise (s""), and brackets [ ].

GLOBAL RULES:
1. STRIP BIBLIOGRAPHIC NOISE: Remove all catalog codes, index/page numbers (e.g., ": 13, 45") from ALL fields.
2. CSV-SAFE: No newlines inside JSON strings (replace with a single space).

TEXT TO PROCESS:
{page_content}"""
def parse_robust_json(content):
    if not content: return None
    try:
        # 寻找首个 { 和最后一个 }，剥离 Markdown 标签
        match = re.search(r'(\{.*\})', content, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        return json.loads(content)
    except:
        return None

def request_with_retry(prompt, max_retries=3):
    for i in range(max_retries):
        if shutdown_event.is_set(): return None, None
        current_key = get_api_key()
        try:
            payload = {
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
            }
            resp = requests.post(
                URL, 
                headers={'Authorization': f'Bearer {current_key}', 'Content-Type': 'application/json'}, 
                json=payload, 
                verify=False, 
                timeout=REQUEST_TIMEOUT
            )
            if resp.status_code == 200:
                res_data = resp.json()
                return res_data['choices'][0]['message']['content'], res_data.get('usage', {})
            elif resp.status_code == 429:
                time.sleep(2 ** i + 1)
            else:
                print(f"⚠️ API 报错 {resp.status_code} (Key首段: {current_key[:8]})")
        except Exception:
            time.sleep(1)
    return None, None

def process_single_page(worker_id, index, page_text, writer, cp_h, f_h):
    global global_id_counter
    if shutdown_event.is_set(): return

    print(f"⚙️  [工人-{worker_id:02d}] 🚀 开始: {index}")
    try:
        content, usage = request_with_retry(build_prompt(str(page_text)))
        if not content: return
        
        res_data = parse_robust_json(content)
        if not res_data: return
        
        items = res_data.get("data", [])
        extracted_rows = []
        for item in items:
            # 应用暴力脱水清洗，确保单行
            t = heavy_clean(item.get('t',''))
            e = heavy_clean(item.get('e',''))
            o = heavy_clean(item.get('o',''))
            
            if t and e:
                with counter_lock:
                    cid = global_id_counter
                    global_id_counter += 1
                extracted_rows.append({
                    'id': cid, 'page_index': index, 'transliteration': t, 'translation': e, 'oral': o
                })

        with file_lock:
            if extracted_rows:
                for row in extracted_rows:
                    writer.writerow(row)
            cp_h.write(f"{index}\n")
            f_h.flush()
            cp_h.flush()
        print(f"✅ [工人-{worker_id:02d}] 完毕 | 页: {index} | 提取: {len(extracted_rows)} 条")
    except Exception as err:
        print(f"❌ [工人-{worker_id:02d}] 报错 | 页: {index}: {err}")

def main():
    global global_id_counter
    
    # 1. 加载断点
    processed_indices = set()
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            processed_indices = {line.strip() for line in f if line.strip()}

    # 2. 计算起始 ID
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8-sig') as f:
            global_id_counter = sum(1 for _ in f) - 1
    global_id_counter = max(0, global_id_counter)

    # 3. 读取任务
    df_all = pd.read_csv(INPUT_FILE, encoding='utf-8-sig')
    df_pending = df_all[~df_all.index.astype(str).isin(processed_indices)].head(TOTAL_PAGES_TO_RUN)
    
    if df_pending.empty:
        print("💡 所有任务已完成。")
        return

    print(f"📡 负载均衡模式启动 | API Key 数量: {len(API_KEYS)} | 并发工人: {MAX_WORKERS}")
    print(f"📊 当前 ID 起点: {global_id_counter}")
    
    f_exists = os.path.exists(OUTPUT_FILE)
    fieldnames = ['id', 'page_index', 'transliteration', 'translation', 'oral']

    with open(OUTPUT_FILE, 'a', newline='', encoding='utf-8-sig') as f_h, \
         open(CHECKPOINT_FILE, 'a', encoding='utf-8') as cp_h:
        
        writer = csv.DictWriter(f_h, fieldnames=fieldnames)
        if not f_exists: writer.writeheader()

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            try:
                futures = []
                for i, (idx, row) in enumerate(df_pending.iterrows()):
                    worker_id = (i % MAX_WORKERS) + 1
                    futures.append(executor.submit(process_single_page, worker_id, idx, row['page_text'], writer, cp_h, f_h))
                
                for future in futures:
                    future.result() 
            except KeyboardInterrupt:
                print("\n🛑 捕捉到中断信号！正在平稳制动...")
                shutdown_event.set()
                executor.shutdown(wait=False, cancel_futures=True)
                print("🏁 任务已安全中止。")
            except Exception as e:
                print(f"🚨 严重运行异常: {e}")

if __name__ == "__main__":
    main()