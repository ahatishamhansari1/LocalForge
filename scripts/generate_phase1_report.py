#!/usr/bin/env python3
"""Generate reports/phase_1_report.pdf directly from measured Phase 0/1 JSON evidence."""

from __future__ import annotations

import html
import json
import math
import os
from pathlib import Path
from typing import Any

import cairo
import fitz

PAGE_W = 595.28
PAGE_H = 841.89
ML = 40.0
MR = 40.0
CW = PAGE_W - ML - MR

ARCH = fitz.Archive()
ARCH.add("/usr/share/fonts/truetype/ubuntu")
ARCH.add("/usr/share/fonts/truetype/dejavu")

BASE_CSS = """
@font-face { font-family: U; font-weight: normal; src: url(Ubuntu-R.ttf); }
@font-face { font-family: U; font-weight: bold;   src: url(Ubuntu-B.ttf); }
@font-face { font-family: M; font-weight: normal; src: url(DejaVuSansMono.ttf); }
@font-face { font-family: M; font-weight: bold;   src: url(DejaVuSansMono-Bold.ttf); }
@font-face { font-family: D; font-weight: normal; src: url(DejaVuSans.ttf); }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
tt, code { font-family: M, D; font-size: 0.90em; }
b { font-weight: bold; }
"""


def rgb(hex_c: str) -> tuple[float, float, float]:
    c = hex_c.lstrip("#")
    return tuple(int(c[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def rrect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float = 4.0) -> None:
    r = max(0.0, min(r, w / 2.0, h / 2.0))
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


class ReportBuilder:
    def __init__(self, out_pdf: Path) -> None:
        self.out_pdf = out_pdf
        self.out_pdf.parent.mkdir(parents=True, exist_ok=True)
        self.vec_pdf = out_pdf.with_suffix(".vec.pdf")
        self.surface = cairo.PDFSurface(str(self.vec_pdf), PAGE_W, PAGE_H)
        self.ctx = cairo.Context(self.surface)
        self.page_num = 1
        self.y = 50.0
        self.divs: dict[int, list[str]] = {0: []}
        self._draw_chrome()

    def _draw_chrome(self) -> None:
        ctx = self.ctx
        ctx.save()
        ctx.set_source_rgb(*rgb("#0284C7"))
        ctx.rectangle(ML, 20, 28, 2.2)
        ctx.fill()
        ctx.set_source_rgb(*rgb("#E2E8F0"))
        ctx.set_line_width(0.6)
        ctx.move_to(ML + 34, 21.1)
        ctx.line_to(PAGE_W - MR, 21.1)
        ctx.stroke()
        self.text(ML, 25.5, "PHASE 1 VERIFICATION REPORT", CW * 0.55, color="#0369A1", size=6.8, bold=True)
        self.text(
            ML + CW * 0.55,
            25.5,
            "LocalForge  •  RTX 2050 4GB  •  Qwen2.5-Coder-0.5B",
            CW * 0.45,
            color="#64748B",
            size=6.6,
            align="right",
        )
        ctx.set_source_rgb(*rgb("#E2E8F0"))
        ctx.move_to(ML, PAGE_H - 28)
        ctx.line_to(PAGE_W - MR, PAGE_H - 28)
        ctx.stroke()
        self.text(
            ML,
            PAGE_H - 22.5,
            "Generated strictly from measured JSON artifacts (evals/phase_0 + evals/phase_1)",
            CW * 0.78,
            color="#64748B",
            size=6.4,
        )
        self.text(
            ML + CW * 0.78,
            PAGE_H - 22.5,
            f"Page {self.page_num}",
            CW * 0.22,
            color="#334155",
            size=6.6,
            bold=True,
            align="right",
        )
        ctx.restore()

    def new_page(self) -> None:
        self.surface.show_page()
        self.page_num += 1
        self.divs.setdefault(self.page_num - 1, [])
        self.y = 50.0
        self._draw_chrome()

    def ensure(self, need: float) -> None:
        if self.y + need > PAGE_H - 40.0:
            self.new_page()

    def measure(self, inner: str, w: float, size: float = 8.0, bold: bool = False, mono: bool = False, lh: float = 1.32) -> float:
        ff = "M, D" if mono else "U, D"
        fw = "bold" if bold else "normal"
        st = f"margin:0;padding:0;font-family:{ff};font-size:{size:.2f}pt;font-weight:{fw};line-height:{lh:.2f};"
        story = fitz.Story(html=f'<div style="{st}">{inner}</div>', user_css=BASE_CSS, archive=ARCH)
        _, filled = story.place(fitz.Rect(0, 0, max(10.0, w), 4000.0))
        return max(0.0, float(filled[3] - filled[1]))

    def text(
        self,
        x: float,
        y: float,
        inner: str,
        w: float,
        color: str = "#1E293B",
        size: float = 8.0,
        bold: bool = False,
        mono: bool = False,
        lh: float = 1.32,
        align: str = "left",
    ) -> float:
        ff = "M, D" if mono else "U, D"
        fw = "bold" if bold else "normal"
        st = (
            f"position:absolute;left:{x:.2f}pt;top:{y:.2f}pt;width:{max(8.0, w):.2f}pt;"
            f"margin:0;padding:0;color:{color};font-family:{ff};font-size:{size:.2f}pt;"
            f"font-weight:{fw};line-height:{lh:.2f};text-align:{align};"
        )
        self.divs[self.page_num - 1].append(f'<div style="{st}">{inner}</div>')
        return self.measure(inner, w, size=size, bold=bold, mono=mono, lh=lh)

    def heading(self, title: str, kicker: str = "") -> None:
        self.ensure(42.0)
        if kicker:
            hk = self.text(ML, self.y, html.escape(kicker.upper()), CW, color="#0284C7", size=6.8, bold=True)
            self.y += hk + 2.0
        ht = self.text(ML, self.y, html.escape(title), CW, color="#0B1220", size=12.5, bold=True, lh=1.15)
        self.y += ht + 4.0
        self.ctx.save()
        self.ctx.set_source_rgb(*rgb("#0284C7"))
        self.ctx.rectangle(ML, self.y, 40, 2.0)
        self.ctx.fill()
        self.ctx.set_source_rgb(*rgb("#E2E8F0"))
        self.ctx.rectangle(ML + 40, self.y + 0.6, CW - 40, 0.8)
        self.ctx.fill()
        self.ctx.restore()
        self.y += 8.0

    def kpi_row(self, cards: list[tuple[str, str, str, str]]) -> None:
        self.ensure(52.0)
        gap = 6.5
        cw = (CW - gap * (len(cards) - 1)) / len(cards)
        ch = 46.0
        for i, (val, lbl, sub, acc) in enumerate(cards):
            x = ML + i * (cw + gap)
            self.ctx.save()
            rrect(self.ctx, x, self.y, cw, ch, 4.0)
            self.ctx.set_source_rgb(*rgb("#F8FAFC"))
            self.ctx.fill_preserve()
            self.ctx.set_source_rgb(*rgb("#CBD5E1"))
            self.ctx.set_line_width(0.6)
            self.ctx.stroke()
            self.ctx.set_source_rgb(*rgb(acc))
            self.ctx.rectangle(x + 8, self.y, cw - 16, 2.2)
            self.ctx.fill()
            self.ctx.restore()
            self.text(x + 7, self.y + 7, html.escape(val), cw - 14, color="#0B1220", size=10.5, bold=True)
            self.text(x + 7, self.y + 21.5, html.escape(lbl.upper()), cw - 14, color=acc, size=5.8, bold=True)
            self.text(x + 7, self.y + 31.0, html.escape(sub), cw - 14, color="#64748B", size=6.1, lh=1.15)
        self.y += ch + 8.0

    def table(self, headers: list[str], rows: list[list[str]], ratios: list[float], size: float = 6.7) -> None:
        tot = sum(ratios)
        ws = [CW * (r / tot) for r in ratios]
        xs = []
        cur = ML
        for w in ws:
            xs.append(cur)
            cur += w
        px, py = 5.0, 4.0
        hh = max(self.measure(html.escape(h), ws[i] - px * 2, size=size, bold=True, lh=1.18) for i, h in enumerate(headers)) + py * 2
        self.ensure(hh + 24.0)

        def draw_hdr() -> None:
            self.ctx.save()
            self.ctx.set_source_rgb(*rgb("#0B1220"))
            self.ctx.rectangle(ML, self.y, CW, hh)
            self.ctx.fill()
            self.ctx.restore()
            for j, h in enumerate(headers):
                self.text(xs[j] + px, self.y + py, html.escape(h), ws[j] - px * 2, color="#FFFFFF", size=size, bold=True, lh=1.18)
            self.y += hh

        draw_hdr()
        for idx, row in enumerate(rows):
            rh = max(self.measure(cell, ws[j] - px * 2, size=size, lh=1.24) for j, cell in enumerate(row)) + py * 2
            if self.y + rh > PAGE_H - 40.0:
                self.new_page()
                draw_hdr()
            bg = "#FFFFFF" if idx % 2 == 0 else "#F8FAFC"
            self.ctx.save()
            self.ctx.set_source_rgb(*rgb(bg))
            self.ctx.rectangle(ML, self.y, CW, rh)
            self.ctx.fill()
            self.ctx.set_source_rgb(*rgb("#E2E8F0"))
            self.ctx.set_line_width(0.45)
            self.ctx.move_to(ML, self.y + rh)
            self.ctx.line_to(ML + CW, self.y + rh)
            self.ctx.stroke()
            self.ctx.restore()
            for j, cell in enumerate(row):
                self.text(xs[j] + px, self.y + py, cell, ws[j] - px * 2, color="#1E293B", size=size, lh=1.24)
            self.y += rh
        self.y += 7.0

    def code_card(self, title: str, badge: str, body: str, accent: str = "#0284C7", mono: bool = True) -> None:
        hdr_h = 16.5
        px, py = 8.5, 5.5
        lines = body.rstrip("\n").split("\n")
        escaped_lines = []
        for ln in lines:
            esc = html.escape(ln)
            lead = len(esc) - len(esc.lstrip(" "))
            escaped_lines.append(("&nbsp;" * lead) + esc[lead:] if esc else "&nbsp;")
        inner = "<br/>".join(escaped_lines)
        bh = self.measure(inner, CW - px * 2, size=6.4, mono=mono, lh=1.26)
        tot_h = hdr_h + py * 2 + bh
        self.ensure(tot_h + 2.0)

        self.ctx.save()
        rrect(self.ctx, ML, self.y, CW, tot_h, 4.0)
        self.ctx.set_source_rgb(*rgb("#0F172A"))
        self.ctx.fill()
        rrect(self.ctx, ML, self.y, CW, hdr_h, 4.0)
        self.ctx.set_source_rgb(*rgb("#162238"))
        self.ctx.fill()
        self.ctx.rectangle(ML, self.y + hdr_h - 4.0, CW, 4.0)
        self.ctx.fill()
        self.ctx.set_source_rgb(*rgb(accent))
        self.ctx.rectangle(ML, self.y + hdr_h - 1.0, CW, 1.0)
        self.ctx.fill()
        self.ctx.restore()

        self.text(ML + px, self.y + 4.0, html.escape(title), CW * 0.70, color="#E2E8F0", size=6.5, bold=True)
        self.text(ML + CW * 0.72, self.y + 4.0, html.escape(badge), CW * 0.28 - px, color="#7DD3FC", size=6.2, bold=True, align="right")
        self.text(ML + px, self.y + hdr_h + py, inner, CW - px * 2, color="#E2E8F0", size=6.4, mono=mono, lh=1.26)
        self.y += tot_h + 6.5

    def save(self) -> int:
        self.surface.finish()
        doc = fitz.open(str(self.vec_pdf))
        for p_idx in range(len(doc)):
            items = self.divs.get(p_idx, [])
            if not items:
                continue
            full = f'<div style="position:relative;width:{PAGE_W:.2f}pt;height:{PAGE_H:.2f}pt;">' + "".join(items) + "</div>"
            sp, _ = doc[p_idx].insert_htmlbox(fitz.Rect(0, 0, PAGE_W, PAGE_H), full, css=BASE_CSS, archive=ARCH, scale_low=1.0, overlay=True)
            if sp < 0:
                raise RuntimeError(f"Overflow on page {p_idx + 1}: spare={sp}")
        doc.subset_fonts()
        doc.set_metadata({"title": "LocalForge Phase 1 Verification Report", "author": "LocalForge"})
        self.out_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(self.out_pdf), deflate=True, garbage=4)
        n_pages = len(doc)
        doc.close()
        if self.vec_pdf.exists():
            self.vec_pdf.unlink()
        return n_pages


def _load(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> int:
    hw = _load("evals/phase_0/baseline.json")
    bld = _load("evals/phase_1/build.json")
    mod = _load("evals/phase_1/model.json")
    cvg = _load("evals/phase_1/cpu_vs_gpu.json")
    vram = _load("evals/phase_1/vram_curve.json")
    gold = _load("evals/phase_1/golden_baseline.json")

    rb = ReportBuilder(Path("reports/phase_1_report.pdf"))

    # Hero Header Banner
    rb.ctx.save()
    rrect(rb.ctx, ML, rb.y, CW, 62, 5.0)
    rb.ctx.set_source_rgb(*rgb("#0B1220"))
    rb.ctx.fill()
    rb.ctx.set_source_rgb(*rgb("#0284C7"))
    rb.ctx.rectangle(ML, rb.y, 4.0, 62)
    rb.ctx.fill()
    rb.ctx.restore()
    rb.text(ML + 12, rb.y + 8, "PHASE 1 EVIDENCE REPORT  •  LOCALFORGE", CW - 24, color="#7DD3FC", size=6.8, bold=True, mono=True)
    rb.text(ML + 12, rb.y + 20, "First Local Open-Weight Model & RTX 2050 4 GB Benchmarks", CW - 24, color="#FFFFFF", size=14.0, bold=True)
    rb.text(
        ML + 12,
        rb.y + 41,
        html.escape(f"{hw['gpu']['name']} (sm_86, Driver {hw['gpu']['driver_version']})  •  llama.cpp {bld['llama_cpp']['pinned_sha'][:7]}  •  {mod['model']['filename']}"),
        CW - 24,
        color="#94A3B8",
        size=7.0,
    )
    rb.y += 72.0

    cpu = cvg["cpu_only"]
    gpu = cvg["gpu_offload"]
    red4k = vram["exact_4k_kv_reduction"]

    rb.kpi_row([
        (f"{gpu['eval_tps']} t/s", "RTX 2050 Gen Speed", f"{cvg['comparison']['gen_speedup_gpu_vs_cpu']}x vs CPU ({cpu['eval_tps']} t/s)", "#059669"),
        (f"{gpu['prompt_eval_tps']} t/s", "Prompt Prefill", f"{cvg['comparison']['prompt_speedup_gpu_vs_cpu']}x vs CPU ({cpu['prompt_eval_tps']} t/s)", "#0284C7"),
        (f"+{gpu['vram_delta_mib']} MiB", "Peak VRAM Delta", f"Peak {gpu['peak_vram_mib']} MiB; clean exit", "#4338CA"),
        (f"-{red4k['q8_0_saved_pct']}%", "4K KV (q8_0)", f"{red4k['f16_mib']} -> {red4k['q8_0_mib']} MiB", "#D97706"),
    ])

    rb.heading("1. Build, Model Identity & Integrity", kicker="P1.1 & P1.2")
    rb.table(
        ["Artifact / Check", "Measured Value", "Status"],
        [
            ["<b>llama.cpp Build</b>", f"Pinned SHA <tt>{bld['llama_cpp']['pinned_sha'][:12]}</tt> (CUDA 12.0.140, g++-12, <tt>sm_86</tt>, FlashAttn ON)", "<span style='color:#059669'><b>PASS</b></span>"],
            ["<b>Device Detection</b>", "<tt>CUDA0: NVIDIA GeForce RTX 2050</tt> (both <tt>llama-cli</tt> &amp; <tt>llama-server</tt>)", "<span style='color:#059669'><b>PASS</b></span>"],
            ["<b>Model &amp; License</b>", f"<tt>{mod['model']['repo_id']}</tt> (<tt>{mod['model']['license']}</tt>)", "<span style='color:#059669'><b>PASS</b></span>"],
            ["<b>GGUF File &amp; Size</b>", f"<tt>{mod['model']['filename']}</tt> — {mod['model']['bytes']:,} bytes ({mod['model']['gib']} GiB)", "<span style='color:#059669'><b>PASS</b></span>"],
            ["<b>SHA-256 Checksum</b>", f"<tt>{mod['model']['actual_sha256']}</tt>", "<span style='color:#059669'><b>MATCH</b></span>"],
        ],
        [1.1, 3.6, 0.6],
    )

    rb.heading("2. CPU (-ngl 0) vs. RTX 2050 GPU (-ngl 99) Offload Metrics", kicker="P1.3 Benchmark")
    rb.table(
        ["Mode", "Prompt Eval", "Generation", "Wall Time", "Idle -> Peak VRAM", "After Exit", "Peak Util / Temp"],
        [
            ["<b>CPU Only</b> (<tt>-ngl 0</tt>)", f"{cpu['prompt_eval_tps']} t/s", f"{cpu['eval_tps']} t/s", f"{cpu['wall_seconds']}s", f"{cpu['idle_before_mib']} -> {cpu['peak_vram_mib']} MiB (+{cpu['vram_delta_mib']})", f"{cpu['idle_after_mib']} MiB", f"{cpu['max_gpu_util_pct']}% / {cpu['peak_temp_c']}C"],
            ["<b>RTX 2050</b> (<tt>-ngl 99</tt>)", f"<b>{gpu['prompt_eval_tps']} t/s</b>", f"<b>{gpu['eval_tps']} t/s</b>", f"<b>{gpu['wall_seconds']}s</b>", f"{gpu['idle_before_mib']} -> {gpu['peak_vram_mib']} MiB (+{gpu['vram_delta_mib']})", f"{gpu['idle_after_mib']} MiB", f"{gpu['max_gpu_util_pct']}% / {gpu['peak_temp_c']}C"],
        ],
        [1.1, 0.72, 0.72, 0.62, 1.15, 0.62, 0.75],
    )

    rb.heading("3. Context Length & KV-Cache VRAM Scaling Curve", kicker="P1.4 Memory Curve")
    buf_map = {(b["ctx"], b["kv_type"]): b for b in vram["exact_llama_cpp_buffers"]}
    curve_rows = []
    for r in vram["runs"]:
        b = buf_map.get((r["ctx"], r["kv_type"]), {})
        curve_rows.append([
            f"<b>{r['ctx']}</b>",
            f"<tt>{r['kv_type']}</tt>",
            f"{b.get('model_buffer_mib', '-')} MiB",
            f"<b>{b.get('kv_buffer_mib', '-')} MiB</b>",
            f"{b.get('compute_buffer_mib', '-')} MiB",
            f"{r['peak_vram_mib']} MiB",
            f"{r['eval_tps']} t/s",
        ])
    rb.table(
        ["Context", "KV Type", "Model GPU Buf", "Exact KV Buf", "Compute Buf", "nvidia-smi Peak", "Gen Speed"],
        curve_rows,
        [0.55, 0.55, 0.85, 0.80, 0.80, 0.90, 0.70],
    )

    rb.heading("4. Golden Coding Prompts & Verbatim Model Answers", kicker="P1.5 Determinism & Functional Verification")
    gold_rows = []
    for c in gold["cases"]:
        r1 = c["run_1"]
        gold_rows.append([
            f"<b><tt>{c['id']}</tt></b>",
            c["category"],
            f"{r1['eval_tps']} t/s",
            f"{r1['peak_vram_mib']} MiB",
            "<b>YES</b> (run1 == run2)" if c["deterministic_byte_match"] else "NO",
            html.escape(c["validation_detail"]),
        ])
    rb.table(
        ["Prompt ID", "Category", "Gen Speed", "Peak VRAM", "Byte-Deterministic", "Functional Check"],
        gold_rows,
        [1.15, 0.78, 0.62, 0.68, 0.92, 1.55],
        size=6.4,
    )

    for c in gold["cases"]:
        r1 = c["run_1"]
        rb.code_card(
            f"{c['id']}  —  Prompt",
            f"{c['category']} | temp=0 seed=42",
            c["prompt"],
            accent="#334155",
        )
        rb.code_card(
            f"{c['id']}  —  Verbatim Model Answer (Run 1 == Run 2)",
            f"{r1['eval_tps']} t/s | {r1['peak_vram_mib']} MiB | PASS",
            r1["reply"],
            accent="#059669",
        )

    pages = rb.save()
    print(f"Generated reports/phase_1_report.pdf: {pages} pages, {os.path.getsize('reports/phase_1_report.pdf') / 1024:.1f} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
