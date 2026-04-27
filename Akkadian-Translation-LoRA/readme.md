# Akkadian-Translation-LoRA: 基于 DeepSeek-V3 增强与多平台微调的古文本翻译系统

[![Kaggle Score](https://img.shields.io/badge/Kaggle_Score-30.5969-gold)](https://www.kaggle.com/)
[![Kaggle Rank](https://img.shields.io/badge/Rank-1589%20/%202674-blue)](https://www.kaggle.com/)
[![Model](https://img.shields.io/badge/Cleaner-DeepSeek--V3-blue)](https://www.deepseek.com/)
[![Platform](https://img.shields.io/badge/API-Huawei_Cloud_ModelArts-red)](https://www.huaweicloud.com/)

## 📝 项目简介
本项目针对 4,000 年前的阿卡德语（Akkadian）商业记录，构建了一套从**出版物原始语料清洗**到**大模型领域微调（SFT）**，再到**分布式推理**的全流程翻译管线。

在 Kaggle 的 **"Deep Past Challenge"** 竞赛中，本项目在 **4 天** 的极短开发周期内，利用纯异步并发清洗方案与 LoRA 轻量化微调，取得了 **30.5969** 的评分，在 **2,674** 支参赛队伍中位列 **1589** 名。该实验有力证明了在低资源语言任务中，**高质量数据清洗**与**高效微调策略**的结合能够突破算力与时间的双重限制。

---

## 📈 竞赛表现与实验结果
| 指标 | 数值 | 备注 |
| :--- | :--- | :--- |
| **Kaggle Score** | **30.5969** | BLEU / 综合语义对齐得分 |
| **最终排名** | **1589 / 2674** | Top 60%，在 4 天开发周期内达成 |
| **开发周期** | **4 Days** | 涵盖从数据清洗到双卡推理上线全流程 |
| **算力成本** | **~5$** | 华为云付费ModelArtsAPI+Kaggle/Colab T4 |

---

## 🚀 核心技术架构

### 1. 深度学习数据清洗（本地环境 + 华为云 API）
针对出版物扫描件存在的数字化噪声（如乱码、格式断裂），本项目采用 **LLM-as-a-Cleaner** 方案：
* **核心模型**：选用 **DeepSeek-V3**，利用其卓越的语义理解能力进行语料修复。
* **基础设施**：基于 **华为云 ModelArts** 部署（`BASE_URL: https://api.modelarts-maas.com/v2`）。
* **高并发工程化**：编写本地异步请求脚本，支持 **10 路 API Key 并发**调用，极速处理 11 万条原始语料。

### 2. LoRA 轻量化微调（AutoDL/Colab/Kaggle）
在受限算力环境下实现领域知识的精准迁移：
* **技术方案**：采用 LoRA (4-bit Quantization) 策略，配置 $r=32, \alpha=64$。
* **平台适配**：`training_autodl.ipynb` 展示了在主流算力租赁平台下的环境快速构建与模型训练能力。

### 3. 分布式并发推理（Kaggle）
* **多卡并行**：利用 Kaggle 双 T4 GPU 环境，实现模型的**双卡并行加载**与推理任务分发，显著降低了推理延时。

---

## 📂 项目目录结构 (Project Structure)
```text
├── data_preprocessing/      # 数据预处理模块
│   ├── llm_download.py      # 基于华为云 API 的 10 路高并发请求脚本
│   ├── llm_warsh_data.py    # 基于 LLM 的语料清洗、对齐与格式化逻辑
│   ├── data_download.md     # 数据集来源及预处理操作说明
│   └── akkadian_parallel_corpus_final.csv # 清洗后的高价值并行语料库
├── training/                # 微调模块
│   └── training_autodl.ipynb # 适配 AutoDL/Kaggle 的 LoRA 训练脚本
├── inference/               # 推理模块
│   └── final.ipynb          # 最终双卡并发推理实现 (Kaggle 环境)
├── requirements.txt         # 环境依赖清单
└── readme.md                # 项目文档说明