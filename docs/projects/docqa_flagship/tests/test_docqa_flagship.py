"""P0 旗舰文档问答项目离线单元测试（纯标准库，无 Pillow/GPU/网络依赖）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_PROJ = Path(__file__).resolve().parents[1]
if str(_PROJ) not in sys.path:
    sys.path.insert(0, str(_PROJ))

import benchmark_vllm_load as load_mod
import build_docqa_dataset as ds_mod
import run_docqa_benchmark as bench_mod


class DocQAFlagshipTests(unittest.TestCase):
    def test_dataset_generation_and_three_route_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl_path = ds_mod.build_dataset(tmp_dir)
            records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(records), 12)
            cats = {r["category"] for r in records}
            self.assertEqual(cats, {"plain_text", "dense_table", "scanned_doc", "cross_page"})
            for r in records:
                self.assertEqual(r["dataset_version"], ds_mod.DATASET_VERSION)
                for p in r["pages"]:
                    self.assertTrue((tmp_dir / p).is_file())

            summaries = []
            for route in bench_mod.ROUTES:
                out_jsonl = tmp_dir / f"res_{route}.jsonl"
                summary = bench_mod.run_benchmark(jsonl_path, route, out_jsonl, dry_run=True)
                self.assertEqual(summary["total"], 12)
                self.assertEqual(summary["errors"], 0)
                self.assertEqual(summary["accuracy"], 1.0)
                summaries.append(summary)

            md = bench_mod.format_compare_markdown(summaries)
            self.assertIn("full_page", md)
            self.assertIn("ocr_assist", md)
            self.assertIn("crop_zoom", md)
            self.assertIn("cross_page", md)

    def test_scoring_modes(self):
        self.assertTrue(bench_mod.score_prediction("编号为 REL-2026-04。", "REL-2026-04", "substring"))
        self.assertTrue(bench_mod.score_prediction("总金额是 388.80 美元", "388.80", "numeric"))
        self.assertFalse(bench_mod.score_prediction("总金额是 360.00 美元", "388.80", "numeric"))
        self.assertTrue(
            bench_mod.score_prediction(
                '```json\n{"page": 2, "approver": "FIN-DIR-09"}\n```',
                '{"page": 2, "approver": "FIN-DIR-09"}',
                "json_fields",
            )
        )

    def test_vllm_load_benchmark_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_log = Path(tmp) / "load.jsonl"
            summary = load_mod.run_load_test(
                None,
                "提取总金额",
                num_requests=6,
                concurrency=3,
                mock=True,
                output_path=out_log,
            )
            self.assertEqual(summary["requests"], 6)
            self.assertEqual(summary["ok"], 6)
            self.assertEqual(summary["errors"], 0)
            self.assertTrue(out_log.is_file())


if __name__ == "__main__":
    unittest.main()
