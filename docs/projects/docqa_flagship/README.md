# 旗舰项目：可复现的多模态文档问答系统（三路线对照 + vLLM 压测）

本项目把 [第五章（推理）](../../chapter5/第五章%20动手跑通你的第一个%20VLM.md)、[第六章（评测）](../../chapter6/第六章%20评测体系与工程选型.md)、[第七章（Demo）](../../chapter7/第七章%20构建一个图像问答%20Demo.md)、[第九章（Serving）](../../chapter9/第九章%20推理部署与%20Serving.md) 与 [Extra01（OCR 与文档理解）](../../Extra-Chapter/Extra01-OCR与文档理解专题.md) 串成一条端到端可复现路线，围绕同一个核心工程问题给出可验证的答案：

> **使用同一个模型（默认 `Qwen/Qwen3-VL-4B-Instruct`），在普通文本、密集表格、模拟扫描件和跨页问答四类文档上，直接喂整页图像、加 OCR 辅助、按需裁剪放大三条路线，准确率和 P95 延迟各变了多少？**

---

## 一、固定版本评测集（`DocQA-Flagship v1.1.0`）

为确保可自由再分发且无版权纠纷，仓库提供纯标准库生成器 `build_docqa_dataset.py`（CC-BY-NC-SA 4.0），一键生成 **10 张确定性文档页 + 16 道标注题**（4 类基础题 × 3 + 4 道高分极小字难例）：

| 题型类别 | 题数 | 代表难点 | 匹配规则 |
| --- | ---: | --- | --- |
| `plain_text` | 3 | 通知与条款中的编号/数值定位 | `substring` / `numeric` |
| `dense_table` | 3 | 多列对齐、区分小计/税额/总额、结构化 JSON 输出 | `numeric` / `json_fields` |
| `scanned_doc` | 3 | 灰底噪点扫描件、底部小字授权码/质检章识别 | `numeric` / `substring` |
| `cross_page` | 3 | 跨 2 页汇总计算、跨页数值差值、页码+字段联合定位 | `numeric` / `json_fields` |
| `fine_print_hard` | 4 | `1800×2400` 高分密集账表/合同附录中的 `7px` 低对比度微缩编号与脚注 | `substring` / `numeric` |

### 第 1 步：生成固定评测集并跑离线冒烟（无需 GPU/API）

> **交互式体验**：习惯在 Jupyter / Colab / AutoDL 里边看图边跑评测的读者，可直接打开 [docqa_flagship.ipynb](./docqa_flagship.ipynb) 逐格完成数据集生成、样例预览、离线 dry-run 与结果汇总。

```bash
python docs/projects/docqa_flagship/build_docqa_dataset.py
python docs/projects/docqa_flagship/run_docqa_benchmark.py --route full_page --dry-run
python -m unittest discover -s docs/projects/docqa_flagship/tests -v
```

---

## 二、双入口运行：同一套脚本支持 API 与本地 GPU

### 入口 A：无本地 GPU（云端 OpenAI 兼容 API）

```bash
export OPENAI_BASE_URL="你的真实接口"
export OPENAI_API_KEY="你的真实密钥"
export MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
```

### 入口 B：本地单卡 8GB～24GB GPU（`Transformers` 直跑，无需 `vLLM`，Windows / Linux 通用）

8GB 显存单卡可直接用 `Qwen/Qwen3-VL-2B-Instruct`（BF16 实测峰值显存约 `4.3 GiB`）；24GB 单卡可将 `--model` 替换为 `Qwen/Qwen3-VL-4B-Instruct`：

```bash
python docs/projects/docqa_flagship/run_docqa_benchmark.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct --route full_page  --output output/docqa_full.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct --route ocr_assist --output output/docqa_ocr.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct --route crop_zoom  --output output/docqa_crop.jsonl
```

### 入口 C：本地单卡 24GB Linux GPU（`vLLM` 服务化）

```bash
vllm serve Qwen/Qwen3-VL-4B-Instruct \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image": 3}' \
  --port 8000

export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="EMPTY"
export MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
```

---

## 三、同模型三路线对照实验与汇总

固定 `temperature=0.0`、`max_tokens=256`，依次运行三条路线并自动输出 Markdown 对比表：

```bash
python docs/projects/docqa_flagship/run_docqa_benchmark.py --route full_page  --output docs/projects/docqa_flagship/results_full.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --route ocr_assist --output docs/projects/docqa_flagship/results_ocr.jsonl
python docs/projects/docqa_flagship/run_docqa_benchmark.py --route crop_zoom  --output docs/projects/docqa_flagship/results_crop.jsonl

python docs/projects/docqa_flagship/run_docqa_benchmark.py --compare \
  docs/projects/docqa_flagship/results_full.jsonl \
  docs/projects/docqa_flagship/results_ocr.jsonl \
  docs/projects/docqa_flagship/results_crop.jsonl
```

### 实测结果记录表

#### 1）8GB 单卡实测基线（`Qwen/Qwen3-VL-2B-Instruct`，`Transformers` BF16，`do_sample=False`，2026-12-08）

- **实测环境**：`NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)` · Driver `560.94` · CUDA `12.6` · Python `3.10.20` · `torch 2.6.0+cu124` · `transformers 4.57.6`
- **评测集与原始结果**：`DocQA-Flagship v1.1.0`（16 题 × 4 条路线 = 64 次确定性推理，错误数均为 0）；逐题原始 JSONL 已归档在仓库中供公开复核：[results_full_page.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_full_page.jsonl) · [results_auto_crop.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_auto_crop.jsonl) · [results_ocr_assist.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_ocr_assist.jsonl) · [results_crop_zoom.jsonl](./results/rtx4060_qwen3_vl_2b_v1.1/results_crop_zoom.jsonl)
- **实验边界说明**：
  1. `auto_crop` 为**真正的两阶段模型自主定位裁剪**（先由模型输出 `{"page", "bbox"}` 再原生分辨率裁剪后二阶段作答，不使用任何人工标注框）。
  2. `ocr_assist` 读取题目预提取的 `ocr_blocks`，衡量的是**无 OCR 引擎漏识时的文本注入上界**；接入真实 OCR 引擎后的端到端增益需单独核算 OCR 误识率与耗时。
  3. `crop_zoom` 使用标注的 `evidence_page` 与 `crop_bbox`，衡量的是**准确定位后的高分裁剪上界**；模型自主定位裁剪框的闭环另见[第八章 `agent_workflow_v2.py`](../../chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md)。
  4. 每条路线共 `16` 题，按向上取整分位数公式，`P95` 等价于该组 16 题中的最大单题耗时（受 1800×2400 高分图主导）。

| 路线 | 总准确率 | `plain_text` | `dense_table` | `scanned_doc` | `cross_page` | `fine_print_hard` | P50 (ms) | P95 (ms) | 峰值显存 (CUDA allocated) |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `full_page`（整页图像） | **87.5%** (14/16) | 3/3 | 3/3 | 3/3 | 3/3 | **2/4** | `8521.9` | `34939.5` | `7541.7 MiB` |
| `auto_crop`（模型自主定位裁剪） | **93.8%** (15/16) | 3/3 | 3/3 | 3/3 | 3/3 | **3/4** | `12521.7` | `85154.8` | `7885.0 MiB` |
| `crop_zoom`（标注框裁剪上界） | **93.8%** (15/16) | 3/3 | 3/3 | 3/3 | 3/3 | **3/4** | `7409.4` | `25125.8` | `7652.8 MiB` |
| `ocr_assist`（模拟 OCR 上界） | **100.0%** (16/16) | 3/3 | 3/3 | 3/3 | 3/3 | **4/4** | `3086.1` | `49906.8` | `8245.0 MiB` |

> **实测结论与典型错题复盘**：
> - **普通清晰页（前 12 题）**：四条路线均达到 `12/12`，无需盲目叠 OCR 或裁剪。
> - **高分微缩字难例（`fine_print_hard`，4 题）**：`full_page` 跌至 **2/4**，在 `docqa-014` 把 `AUD-9482-X7` 误读为 `AUD-9482-K7`、在 `docqa-016` 把 `SLA-6193-K2` 误读为 `SLA-5193-K2`（典型的 7px 灰字单字符混淆）。
> - **`auto_crop` vs `crop_zoom` 对比**：不借助任何人工标注框，两阶段 `auto_crop` 即可将准确率从 `87.5%` 追平到标注上界 **`93.8%`**（`fine_print_hard 3/4`），但代价是两次高分前向导致 P50 从 `8.5s` 升至 `12.5s`（+47%）、P95 升至 `85.2s`。
> - **`ocr_assist` 收益与显存代价**：在无 OCR 误差的上界条件下拿到 `16/16`，但长上下文 + 高分图使峰值显存冲到 `8245.0 MiB`（在 8GB 卡上轻微溢出到共享显存），导致 `P95` 飙升至 `49.9s`。完整参考交付报告见 [毕业项目参考样例：RTX 4060 文档问答三路线评测](../capstone_example_docqa.md)。

### 启动端到端 PDF 拆页与路线对比 Web Demo

支持直接上传 PDF（需 `pymupdf`）或文档图片，在界面上实时对比 `full_page` 与两阶段 `auto_crop`：

```bash
pip install gradio pymupdf
python docs/projects/docqa_flagship/app_docqa_demo.py --backend transformers --model Qwen/Qwen3-VL-2B-Instruct
```

#### 2）24GB 单卡 `Qwen/Qwen3-VL-4B-Instruct`（`vLLM` 路线，🚧 待 24GB Linux 单卡实跑回填）

| 路线 | 总准确率 | `plain_text` | `dense_table` | `scanned_doc` | `cross_page` | P50 (ms) | P95 (ms) | 峰值显存 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `full_page`（整页图像） | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ |
| `ocr_assist`（OCR 文本辅助） | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ |
| `crop_zoom`（按需裁剪放大） | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ | _待实测_ |

---

## 四、vLLM 固定负载压测脚本

服务启动后，在固定图片与固定并发度下采集 QPS、错误率与 P50/P95 延迟（先用 `--mock` 离线自检，再连真实服务）：

```bash
# 离线自检
python docs/projects/docqa_flagship/benchmark_vllm_load.py --mock --num-requests 8 --concurrency 4

# 真实单卡压测（并发 1 / 4 / 8 各跑一组并保留原始 JSONL）
python docs/projects/docqa_flagship/benchmark_vllm_load.py \
  --image docs/projects/docqa_flagship/images/invoice_table_p1.png \
  --num-requests 20 --concurrency 4 \
  --output docs/projects/docqa_flagship/vllm_load_c4.jsonl
```

| 硬件 / 驱动 / CUDA / vLLM 版本 | 并发数 | 请求数 | 错误率 | QPS | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | --- | --- | --- | --- |
| _待实测回填_ | 1 / 4 / 8 | 20 | _待实测_ | _待实测_ | _待实测_ | _待实测_ |

---

## 五、如何提交你的独立复现报告

欢迎走通 API 路线或本地单卡 GPU 路线的同学，在 GitHub 提交 **「复现报告」Issue**（使用仓库内置模板），附上你的环境版本、三路线对比表与原始 JSONL 摘要，我们会把验证通过的记录同步进 [全书验证状态与兼容矩阵](../../VERIFICATION_MATRIX.md)。

## 导航

- 返回：[前言](../../前言.md) | [毕业项目模板](../CAPSTONE_TEMPLATE.md) | [验证状态矩阵](../../VERIFICATION_MATRIX.md)
