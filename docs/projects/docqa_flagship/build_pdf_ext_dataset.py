"""生成可再分发的单页与多页样例 PDF 评测扩展集（保留原 16 题回归集不变）。

用于验收两项端到端能力：
  1. 高区分度本地扩展评测（小字表格、低清扫描、2 页跨页 PDF 细则）
  2. app_docqa_demo.py 的真实 PDF 上传 -> PyMuPDF 拆页 -> 8GB 本地 Transformers 问答链路

运行：
    python docs/projects/docqa_flagship/build_pdf_ext_dataset.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))

from sample_images import Canvas


def _add_speckles(canvas: Canvas, step: int = 31) -> None:
    for y in range(10, canvas.height - 10, 17):
        for x in range(10, canvas.width - 10, step):
            if (x * 5 + y * 11) % 7 == 0:
                canvas.rect(x, y, 2, 2, (192, 190, 185))


def _save_pngs_as_pdf(png_bytes_list: list[bytes], out_pdf: Path) -> None:
    from PIL import Image

    imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in png_bytes_list]
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    if len(imgs) == 1:
        imgs[0].save(out_pdf, "PDF", resolution=150.0)
    else:
        imgs[0].save(out_pdf, "PDF", resolution=150.0, save_all=True, append_images=imgs[1:])


def build_pdf_samples(samples_dir: Path) -> Path:
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. 单页高分小字账单 PDF（1600x2200）
    c1 = Canvas(1600, 2200, (246, 245, 242))
    _add_speckles(c1, step=41)
    c1.rect(40, 40, 1520, 82, (28, 52, 84))
    c1.text(64, 62, "CLOUD CLUSTER BILLING STATEMENT - 2026Q4", scale=3, color=(255, 255, 255))
    c1.rect(40, 150, 1520, 40, (226, 232, 242))
    c1.text(64, 162, "SKU-ID       CLUSTER    HOURS    RATE-USD    SUBTOTAL", scale=2, color=(25, 35, 50))
    for i in range(30):
        y = 212 + i * 54
        if i % 2 == 1:
            c1.rect(40, y - 6, 1520, 44, (238, 240, 244))
        if i == 19:
            c1.text(64, y + 6, "SKU-020      CL-WEST     142      3.25       461.50", scale=1, color=(102, 105, 112))
        else:
            hrs = 80 + i * 5
            sub = hrs * 2.5
            c1.text(64, y + 4, f"SKU-{i+1:03d}      CL-EAST     {hrs:03d}      2.50       {sub:6.2f}", scale=2, color=(45, 50, 58))
    c1.rect(40, 1880, 1520, 3, (145, 150, 160))
    c1.text(64, 1930, "NET SETTLEMENT USD: 8420.50", scale=2, color=(25, 85, 45))
    c1.text(64, 2020, "AUDIT RECEIPT KEY: BIL-4829-M3", scale=1, color=(112, 112, 112))
    single_pdf = samples_dir / "sample_single_table.pdf"
    _save_pngs_as_pdf([c1.png()], single_pdf)

    # 2. 两页跨页低清扫描审计 PDF（每页 1400x2000）
    p1 = Canvas(1400, 2000, (234, 232, 226))
    _add_speckles(p1, step=29)
    p1.rect(40, 40, 1320, 76, (44, 66, 94))
    p1.text(64, 62, "MULTI-PAGE CAPACITY AUDIT - PAGE 1 OF 2", scale=3, color=(255, 255, 255))
    for i in range(18):
        y = 170 + i * 74
        p1.text(64, y, f"ZONE A-{i+1:02d} RESERVED GPU QUOTA: {12 + i * 2} CARDS", scale=2, color=(65, 68, 72))
    p1.text(64, 1620, "ZONE A VERIFIED TOTAL: 214.5 KWH", scale=2, color=(45, 50, 55))
    p1.text(64, 1760, "PAGE 1 SEAL CODE: ZNA-3910-P1", scale=1, color=(116, 116, 112))

    p2 = Canvas(1400, 2000, (234, 232, 226))
    _add_speckles(p2, step=29)
    p2.rect(40, 40, 1320, 76, (44, 66, 94))
    p2.text(64, 62, "MULTI-PAGE CAPACITY AUDIT - PAGE 2 OF 2", scale=3, color=(255, 255, 255))
    for i in range(18):
        y = 170 + i * 74
        p2.text(64, y, f"ZONE B-{i+1:02d} RESERVED GPU QUOTA: {10 + i * 2} CARDS", scale=2, color=(65, 68, 72))
    p2.text(64, 1620, "ZONE B VERIFIED TOTAL: 185.5 KWH", scale=2, color=(45, 50, 55))
    p2.text(64, 1760, "FINAL AUDITOR CODE: AUD-7104-Q9", scale=1, color=(116, 116, 112))
    multi_pdf = samples_dir / "sample_multipage_audit.pdf"
    _save_pngs_as_pdf([p1.png(), p2.png()], multi_pdf)

    records = [
        {
            "id": "pdf-ext-001",
            "pdf": "samples/sample_single_table.pdf",
            "category": "pdf_tiny_table",
            "evidence_page": 1,
            "question": "在单页账单 PDF 中，SKU-020 这一行的小计（SUBTOTAL）是多少美元？只回答数字。",
            "reference": "461.50",
            "match_mode": "numeric",
        },
        {
            "id": "pdf-ext-002",
            "pdf": "samples/sample_single_table.pdf",
            "category": "pdf_fine_footer",
            "evidence_page": 1,
            "question": "单页账单 PDF 底部的极小字审计回执码（AUDIT RECEIPT KEY）是什么？请直接给出精确编号。",
            "reference": "BIL-4829-M3",
            "match_mode": "substring",
        },
        {
            "id": "pdf-ext-003",
            "pdf": "samples/sample_multipage_audit.pdf",
            "category": "pdf_cross_page_math",
            "evidence_page": 2,
            "question": "跨页计算：第 1 页 ZONE A VERIFIED TOTAL 与第 2 页 ZONE B VERIFIED TOTAL 合计是多少 KWH？只回答数字。",
            "reference": "400.0",
            "match_mode": "numeric",
        },
        {
            "id": "pdf-ext-004",
            "pdf": "samples/sample_multipage_audit.pdf",
            "category": "pdf_cross_page_fine_scan",
            "evidence_page": 2,
            "question": "两页审计扫描 PDF 中，第 2 页底部的最终审计员编号（FINAL AUDITOR CODE）是什么？请直接给出精确编号。",
            "reference": "AUD-7104-Q9",
            "match_mode": "substring",
        },
    ]
    jsonl_path = samples_dir / "dataset_pdf_ext.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return jsonl_path


if __name__ == "__main__":
    out = build_pdf_samples(Path(__file__).resolve().parent / "samples")
    print(f"Generated redistributable PDF extension dataset: {out} (2 PDFs, 4 items)")
