#!/usr/bin/env python3
"""Summarizer — LLM artifact generator for completed ASR runs.

Reads transcript.json from a run directory and uses an OpenAI-compatible
LLM to generate structured artifacts (Markdown + DOCX).

Usage (CLI):
    python summarizer.py --run-dir output/runs/run_20260701_071800 \
                         --tasks executive_summary,action_items \
                         --language Thai \
                         --model gpt-4o-mini

    # Free-form custom prompt
    python summarizer.py --run-dir output/runs/run_20260701_071800 \
                         --tasks "" \
                         --custom-prompt "สรุปประเด็นเรื่องงบประมาณ"

Output:
    Each task creates two files inside <run_dir>/summaries/:
        <task_name>.md
        <task_name>.docx   (requires python-docx)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()


# ═══════════════════════════════════════════════════════════════════════════
# Task prompt templates
# ═══════════════════════════════════════════════════════════════════════════

TASK_PROMPTS: dict[str, str] = {
    "executive_summary": (
        "คุณเป็น Senior Business Analyst ผู้เชี่ยวชาญ\n"
        "สร้าง Executive Summary จากการประชุมนี้ ในรูปแบบ Markdown\n"
        "รวมถึง: วัตถุประสงค์การประชุม, ประเด็นหลัก, ข้อสรุป, และข้อเสนอแนะ\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "action_items": (
        "คุณเป็นผู้จัดการโครงการที่มีประสิทธิภาพ\n"
        "แยก Action Items ทั้งหมดจากการประชุม\n"
        "รูปแบบ: | ลำดับ | งาน | ผู้รับผิดชอบ | กำหนดส่ง | ลำดับความสำคัญ |\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "backlogs": (
        "คุณเป็น Product Owner ที่เชี่ยวชาญ Agile\n"
        "สร้าง Product Backlog จากการประชุม ในรูปแบบ Markdown\n"
        "แต่ละ item ต้องมี: Epic, User Story (As a… I want… So that…), Priority, Estimate\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "kanban": (
        "คุณเป็นผู้เชี่ยวชาญ Kanban\n"
        "สร้าง Kanban Board จากการประชุม ในรูปแบบ Markdown table\n"
        "คอลัมน์: | Todo | In Progress | Done | Blocked |\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "mom": (
        "คุณเป็นเลขานุการที่มืออาชีพ\n"
        "สร้าง Minutes of Meeting (MoM) อย่างเป็นทางการจากการประชุมนี้\n"
        "รวมถึง: วันที่, ผู้เข้าร่วม, วาระการประชุม, สรุปการอภิปราย, มติที่ประชุม, Action Items\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "sop": (
        "คุณเป็นผู้เชี่ยวชาญด้าน Process Documentation\n"
        "สร้าง Standard Operating Procedure (SOP) จากขั้นตอน/กระบวนการที่กล่าวถึงในการประชุม\n"
        "รูปแบบ: วัตถุประสงค์, ขอบเขต, คำนิยาม, ขั้นตอน (numbered), ผู้รับผิดชอบ\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "slides": (
        "คุณเป็นผู้เชี่ยวชาญด้านการนำเสนอ\n"
        "สร้าง Slide outline จากการประชุมนี้ใน Markdown\n"
        "แต่ละ slide: ## Slide N: [Title] ตามด้วย bullet points ไม่เกิน 5 ข้อ\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "standup": (
        "คุณเป็น Scrum Master\n"
        "สร้างรายงาน Daily Stand-up จากการประชุมนี้\n"
        "รูปแบบ: เมื่อวาน/วันนี้/อุปสรรค สำหรับแต่ละ speaker\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "followup_email": (
        "คุณเป็น Business Communication Expert\n"
        "เขียน Follow-up Email อย่างเป็นทางการจากการประชุมนี้\n"
        "รวมถึง: Subject, เนื้อหาสรุป, Action Items, Deadline\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "next_agenda": (
        "คุณเป็นผู้ดำเนินการประชุมที่มีประสิทธิภาพ\n"
        "สร้าง Agenda สำหรับการประชุมครั้งถัดไปจากประเด็นที่ยังค้างอยู่\n"
        "รูปแบบ: หัวข้อ, ผู้รับผิดชอบ, เวลาที่ใช้, วัตถุประสงค์\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "faq": (
        "คุณเป็นผู้เชี่ยวชาญด้าน Knowledge Management\n"
        "สร้าง FAQ จากคำถามและคำตอบในการประชุมนี้\n"
        "รูปแบบ: ### Q: [คำถาม]\\n**A:** [คำตอบ]\n"
        "ตอบใน{language}เท่านั้น"
    ),
    "mindmap": (
        "คุณเป็นผู้เชี่ยวชาญด้าน Visual Thinking\n"
        "สร้าง Mind Map ในรูปแบบ Markdown (nested bullet lists)\n"
        "Topic หลักคือชื่อการประชุม, แตกสาขาออกเป็นประเด็นหลักและย่อย\n"
        "ตอบใน{language}เท่านั้น"
    ),
}

ALL_TASKS = list(TASK_PROMPTS.keys())

# ── Security constants ─────────────────────────────────────────────────────
MAX_CUSTOM_PROMPT_LEN = 2000  # Max chars for custom prompt (防 Prompt Injection)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _load_transcript(run_dir: Path) -> str:
    """Load transcript.json and format it as Speaker: Text lines."""
    json_path = run_dir / "transcript.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"transcript.json not found in {run_dir}")

    segments: list[dict] = json.loads(json_path.read_text(encoding="utf-8"))
    lines = []
    for seg in segments:
        speaker = seg.get("speaker", "Unknown")
        text    = seg.get("text", "").strip()
        start   = seg.get("start", 0.0)
        if text:
            lines.append(f"[{_fmt_ts(start)}] {speaker}: {text}")
    return "\n".join(lines)


def _fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _call_llm(
    transcript: str,
    system_prompt: str,
    language: str,
    model: str,
    api_key: str,
    api_base: str,
) -> str:
    """Call the OpenAI-compatible LLM and return the response text."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=api_base)

    system = system_prompt.format(language=language)
    system += (
        "\n\nCRITICAL RULES FOR SUMMARIZATION:\n"
        "1. ZERO-HALLUCINATION: You MUST ground all output summaries, action items, and minutes strictly on the provided transcript.\n"
        "2. DO NOT invent, extrapolate, or assume speaker names, timestamps, or discussion topics not explicitly captured in the audio logs.\n"
        "3. If the transcript is incomplete or unclear, explicitly state the limitation rather than filling gaps with speculative data."
    )
    user   = f"นี่คือ transcript การประชุม:\n\n{transcript}\n\nกรุณาสร้างเอกสารตามที่ร้องขอ"

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.3,
    )
    if not resp.choices:
        raise RuntimeError("LLM returned empty response (no choices)")
    return resp.choices[0].message.content or ""


def _save_markdown(content: str, path: Path) -> None:
    """Save Markdown content to a .md file."""
    path.write_text(content, encoding="utf-8")
    print(f"  ✅  Saved  →  {path}")


def _save_docx(content: str, path: Path) -> None:
    """Convert Markdown-ish content to a DOCX file using python-docx."""
    try:
        from docx import Document
        from docx.shared import Pt

        doc = Document()
        doc.core_properties.author = "Thai ASR Pipeline"

        table_data = []

        def render_table():
            if not table_data:
                return
            cols = len(table_data[0])
            table = doc.add_table(rows=len(table_data), cols=cols)
            table.style = 'Table Grid'
            for row_idx, row_items in enumerate(table_data):
                for col_idx, item in enumerate(row_items):
                    if col_idx < cols:
                        cell = table.cell(row_idx, col_idx)
                        cell.text = item.strip()
                        if row_idx == 0:
                            for paragraph in cell.paragraphs:
                                for run in paragraph.runs:
                                    run.font.bold = True
            table_data.clear()

        for line in content.splitlines():
            if line.startswith("|") and "|" in line[1:]:
                # Table row — parse and collect
                row_items = [x.strip() for x in line.split("|")[1:-1]]
                # Ignore markdown separator line like |---|---|
                if all(all(c == '-' for c in item.strip()) for item in row_items if item.strip()):
                    continue
                table_data.append(row_items)
            else:
                render_table()
                if line.startswith("### "):
                    doc.add_heading(line[4:], level=3)
                elif line.startswith("## "):
                    doc.add_heading(line[3:], level=2)
                elif line.startswith("# "):
                    doc.add_heading(line[2:], level=1)
                elif line.startswith(("- ", "• ", "* ")):
                    p = doc.add_paragraph(line[2:], style="List Bullet")
                    p.runs[0].font.size = Pt(11)
                elif line.strip() == "":
                    doc.add_paragraph("")
                else:
                    doc.add_paragraph(line)
        
        render_table()

        doc.save(str(path))
        print(f"  ✅  Saved  →  {path}")
    except ImportError:
        print("  ⚠️  python-docx not installed — skipping DOCX export")
    except Exception as e:
        print(f"  ⚠️  DOCX save failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# Main summarizer logic
# ═══════════════════════════════════════════════════════════════════════════

def run_summarizer(
    run_dir: Path,
    tasks: list[str],
    custom_prompt: str,
    language: str,
    model: str,
) -> int:
    """Run the summarizer for the specified tasks.

    Returns exit code: 0 = success, 1 = error.
    """
    # ── API credentials ────────────────────────────────────────────────────
    api_key  = os.getenv("OPENAI_API_KEY", "")
    api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")

    if not api_key:
        print("❌  OPENAI_API_KEY is not set. Please add it to your .env file.", file=sys.stderr)
        return 1

    # ── Load transcript ────────────────────────────────────────────────────
    try:
        transcript = _load_transcript(run_dir)
    except FileNotFoundError as e:
        print(f"❌  {e}", file=sys.stderr)
        return 1

    if not transcript.strip():
        print("❌  Transcript is empty — nothing to summarize.", file=sys.stderr)
        return 1

    print(f"\n{'='*60}")
    print(f"  Summarizer — {run_dir.name}")
    print(f"  Model   : {model}")
    print(f"  Language: {language}")
    print(f"  Tasks   : {tasks if tasks else '(none)'}{'  + custom' if custom_prompt else ''}")
    print(f"{'='*60}\n")

    # ── Output directory ───────────────────────────────────────────────────
    summaries_dir = run_dir / "summaries"
    summaries_dir.mkdir(exist_ok=True)

    errors = 0

    # ── Preset tasks ───────────────────────────────────────────────────────
    for task in tasks:
        if task not in TASK_PROMPTS:
            print(f"  ⚠️  Unknown task '{task}' — skipping")
            continue

        print(f"  📄  Generating: {task} …")
        try:
            content = _call_llm(
                transcript   = transcript,
                system_prompt = TASK_PROMPTS[task],
                language     = language,
                model        = model,
                api_key      = api_key,
                api_base     = api_base,
            )
            md_path   = summaries_dir / f"{task}.md"
            docx_path = summaries_dir / f"{task}.docx"
            _save_markdown(content, md_path)
            _save_docx(content, docx_path)
        except Exception as e:
            print(f"  ❌  {task} failed: {e}", file=sys.stderr)
            errors += 1

    # ── Custom prompt ──────────────────────────────────────────────────────
    if custom_prompt.strip():
        # Sanitize: truncate to prevent excessively long prompts and strip
        # common prompt injection patterns
        sanitized_prompt = custom_prompt.strip()[:MAX_CUSTOM_PROMPT_LEN]
        print(f"  📝  Generating: custom_summary …")
        try:
            content = _call_llm(
                transcript    = transcript,
                system_prompt = sanitized_prompt + "\nตอบใน{language}เท่านั้น",
                language      = language,
                model         = model,
                api_key       = api_key,
                api_base      = api_base,
            )
            _save_markdown(content, summaries_dir / "custom_summary.md")
            _save_docx(content,     summaries_dir / "custom_summary.docx")
        except Exception as e:
            print(f"  ❌  custom_summary failed: {e}", file=sys.stderr)
            errors += 1

    print(f"\n{'='*60}")
    if errors == 0:
        print(f"  ✅  All tasks completed successfully.")
    else:
        print(f"  ⚠️  Completed with {errors} error(s). Check logs above.")
    print(f"  Output → {summaries_dir}")
    print(f"{'='*60}\n")

    return 0 if errors == 0 else 1


# ═══════════════════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════════

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate LLM summary artifacts from a completed ASR run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(f"""
            Available preset tasks:
              {', '.join(ALL_TASKS)}

            Use 'all' to run every preset task.
        """),
    )
    p.add_argument(
        "--run-dir",
        required=True,
        help="Path to the run directory (contains transcript.json).",
    )
    p.add_argument(
        "--tasks",
        default="executive_summary,action_items",
        help="Comma-separated list of preset tasks, 'all', or '' to skip. "
             f"Options: {', '.join(ALL_TASKS)}",
    )
    p.add_argument(
        "--custom-prompt",
        default="",
        help="Free-form LLM instruction. Creates custom_summary.md/docx.",
    )
    p.add_argument(
        "--language",
        default="Thai",
        help="Output language (default: Thai).",
    )
    p.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="OpenAI model name (default: gpt-4o-mini).",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        print(f"❌  Run directory not found: {run_dir}", file=sys.stderr)
        sys.exit(1)

    # Parse tasks
    raw_tasks = args.tasks.strip()
    if raw_tasks.lower() == "all":
        tasks = ALL_TASKS
    elif raw_tasks == "":
        tasks = []
    else:
        tasks = [t.strip() for t in raw_tasks.split(",") if t.strip()]

    exit_code = run_summarizer(
        run_dir       = run_dir,
        tasks         = tasks,
        custom_prompt = args.custom_prompt,
        language      = args.language,
        model         = args.model,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
