import os
from huggingface_hub import snapshot_download

# ================= 1. 配置路径 (保存至当前目录) =================
MODEL_NAME = "unsloth/gemma-3-12b-it-bnb-4bit"
# 💡 修改为当前目录
SAVE_PATH = "./gemma-3-12b-it-bnb-4bit"

print(f"🚀 正在从 Hugging Face 官方通道拉取 {MODEL_NAME}...")

# ================= 2. 执行下载 =================
try:
    path = snapshot_download(
        repo_id=MODEL_NAME,
        local_dir=SAVE_PATH,
        local_dir_use_symlinks=False, 
        token=False,                  
        ignore_patterns=["*.msgpack", "*.h5", "*.ot"] 
    )
    print(f"\n下载成功！模型已保存至: {path}")
except Exception as e:
    print(f"\n❌ 下载失败。错误详情: {e}")

# ================= 3. 验证结果 =================
print("\n" + "="*30)
print("最终文件夹内容：")
if os.path.exists(SAVE_PATH):
    os.system(f"ls -lh {SAVE_PATH}")