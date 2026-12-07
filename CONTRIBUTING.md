# 参与贡献指南（Contributing to Start-MLLM）

感谢你愿意参与共建 `Start-MLLM`！无论你是修正一个错别字、提交一份单卡 GPU 复现报告，还是接手一个独立专题，每一份贡献都会让这份中文多模态大模型教程更扎实。

## 一、最适合社区直接接手的 4 类贡献

| 贡献类型 | 对应目录 | 独立验收命令 |
| --- | --- | --- |
| **1. 提交真实 API / GPU 复现报告** | `docs/projects/docqa_flagship/`、`docs/chapter4~9/` | 使用「复现报告」Issue 模板提交实测日志与版本信息 |
| **2. 完善场景专题（OCR / 多图 / 长图 / Serving）** | `docs/Extra-Chapter/` | `python scripts/check_docs.py` + `python -m unittest discover -s docs/tests -v` |
| **3. 补充离线实验与单元测试** | `docs/foundation/code/`、`docs/chapter*/code/` | `python scripts/run_tests.py`（须在纯标准库环境下通过，不依赖下载权重或联网） |
| **4. 毕业项目与实战案例展示** | `docs/projects/CAPSTONE_TEMPLATE.md` | 使用「毕业项目投稿」Issue 模板，附启动命令、结果表与错例复盘 |

## 二、提交 PR 前的本地必跑检查

所有 PR 都会自动触发 GitHub Actions（覆盖 Ubuntu Python 3.10 与 Windows Python 3.13）。提交前请在仓库根目录运行：

```bash
python scripts/run_tests.py
python scripts/check_docs.py
git diff --check
```

## 三、编写与测试约定

1. **绝不伪造实测数据**：未在真实硬件或真实 API 上跑出的显存、速度、准确率必须标为 `_待实测_` 或 `🚧 建设中`，实测记录须附日期、硬件/驱动/库版本与对应 Commit。
2. **离线测试保持零外网依赖**：`docs/**/test_*.py` 在纯 Python 标准库环境（无 Pillow、无 PyTorch、无网络）下也应能正常通过或显式 `skipUnless`。
3. **跨页锚点使用显式 HTML `id`**：如 `<a id="section-anchor"></a>`，以同时兼容 GitHub 与 Docsify 渲染。
4. **所有 arXiv 论文链接保持可追溯**：新增论文引用时，同步将其 arXiv ID 登记到 `docs/tests/test_arxiv_citations.py` 的 `VERIFIED_ARXIV_IDS` 中。
