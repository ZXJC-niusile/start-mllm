"""发版前复测总入口：分层执行离线 CI、可选单卡 GPU 冒烟与可选真实 API 冒烟，输出结构化复测报告。

用法：
    # 1. 日常/PR 离线全检
    python scripts/release_preflight.py

    # 2. 发版前加跑本地单卡 GPU 冒烟（MiniLLaVA 保存重载 + DocQA 单测）
    python scripts/release_preflight.py --gpu-smoke --report output/release_preflight.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_step(name: str, cmd: list[str]) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    elapsed_s = round(time.perf_counter() - t0, 2)
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-8:]
    return {
        "name": name,
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "status": "pass" if proc.returncode == 0 else "fail",
        "elapsed_s": elapsed_s,
        "tail": "\n".join(tail),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-smoke", action="store_true", help="附加运行本地 GPU MiniLLaVA 保存重载冒烟")
    parser.add_argument("--report", type=Path, default=None, help="可选：保存 JSON 复测报告路径")
    args = parser.parse_args()

    py = sys.executable
    steps = [
        ("docs_links_and_fences", [py, "scripts/check_docs.py"]),
        ("offline_unit_tests", [py, "scripts/run_tests.py"]),
        ("git_whitespace_check", ["git", "diff", "--check"]),
    ]
    if args.gpu_smoke:
        steps.append(
            (
                "gpu_minillava_smoke",
                [
                    py,
                    "docs/chapter11/code/mini_llava.py",
                    "--stage1-epochs",
                    "4",
                    "--stage2-epochs",
                    "10",
                    "--save-dir",
                    "output/preflight_minillava_ckpt",
                ],
            )
        )

    results = [_run_step(name, cmd) for name, cmd in steps]
    failed = [r for r in results if r["status"] != "pass"]
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "overall": "pass" if not failed else "fail",
        "steps": results,
    }

    print("| 检查项 | 状态 | 耗时 (s) |")
    print("| --- | :---: | ---: |")
    for r in results:
        icon = "PASS" if r["status"] == "pass" else "FAIL"
        print(f"| {r['name']} | {icon} | {r['elapsed_s']} |")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved preflight report: {args.report}")

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
