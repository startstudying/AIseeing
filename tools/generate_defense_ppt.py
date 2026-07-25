"""Generate the AIseeing defense PPT and companion speaking notes.

This script is intentionally presentation-only. It does not modify runtime
code; it creates a PPTX, visual assets, and a Markdown handout grounded in
files that are already present in the repository.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from textwrap import dedent

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Cm, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "defense_ppt"
ASSET_DIR = OUT_DIR / "assets"
PPTX_PATH = ROOT / "AIseeing_课堂行为识别答辩PPT.pptx"
MD_PATH = ROOT / "AIseeing_课堂行为识别答辩PPT_完整内容.md"

PRIMARY = "2563EB"
PRIMARY_2 = "4F46E5"
ACCENT = "10B981"
WARNING = "F59E0B"
ERROR = "EF4444"
INK = "0F172A"
MUTED = "64748B"
BG = "F8FAFC"
PANEL = "FFFFFF"
LINE = "DDE7F3"


def rgb(hex_color: str) -> RGBColor:
    hex_color = hex_color.strip("#")
    return RGBColor(
        int(hex_color[0:2], 16),
        int(hex_color[2:4], 16),
        int(hex_color[4:6], 16),
    )


def pil_color(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.strip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def wrap_text_by_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for ch in paragraph:
            trial = current + ch
            bbox = draw.textbbox((0, 0), trial, font=font)
            if bbox[2] - bbox[0] <= max_width or not current:
                current = trial
            else:
                lines.append(current)
                current = ch
        if current:
            lines.append(current)
    return lines


def draw_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: str = PANEL,
    outline: str = LINE,
    radius: int = 18,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=pil_color(fill), outline=pil_color(outline), width=width)


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: str = PRIMARY,
    width: int = 4,
) -> None:
    draw.line([start, end], fill=pil_color(color), width=width)
    x1, y1 = start
    x2, y2 = end
    if x2 >= x1:
        head = [(x2, y2), (x2 - 14, y2 - 8), (x2 - 14, y2 + 8)]
    else:
        head = [(x2, y2), (x2 + 14, y2 - 8), (x2 + 14, y2 + 8)]
    draw.polygon(head, fill=pil_color(color))


def save_architecture_flow(path: Path) -> None:
    img = Image.new("RGB", (1500, 620), pil_color(BG))
    draw = ImageDraw.Draw(img)
    title_font = load_font(36, True)
    label_font = load_font(24, True)
    body_font = load_font(18)
    small_font = load_font(15)
    draw.text((60, 42), "从课堂画面到教师可读反馈的当前链路", fill=pil_color(INK), font=title_font)
    steps = [
        ("视频 / 图片", "输入帧或离线素材"),
        ("YOLOv8 检测", "label · confidence · bbox"),
        ("行为序列", "按学生与时间窗聚合"),
        ("规则推理", "ProxyStateEngine"),
        ("FastAPI", "/infer · /rules"),
        ("可解释报告", "状态 + 原因 + 证据"),
    ]
    x, y, w, h, gap = 55, 170, 205, 175, 28
    for i, (title, body) in enumerate(steps):
        bx = x + i * (w + gap)
        color = PRIMARY if i in (1, 4) else ACCENT if i in (3, 5) else PRIMARY_2
        draw_card(draw, (bx, y, bx + w, y + h), fill="FFFFFF", outline=color, radius=22, width=3)
        draw.ellipse((bx + 18, y + 18, bx + 58, y + 58), fill=pil_color(color))
        draw.text((bx + 30, y + 26), str(i + 1), fill=(255, 255, 255), font=small_font, anchor="mm")
        draw.text((bx + 22, y + 80), title, fill=pil_color(INK), font=label_font)
        for j, line in enumerate(wrap_text_by_width(draw, body, body_font, w - 42)):
            draw.text((bx + 22, y + 120 + j * 26), line, fill=pil_color(MUTED), font=body_font)
        if i < len(steps) - 1:
            draw_arrow(draw, (bx + w + 6, y + h // 2), (bx + w + gap - 10, y + h // 2))
    note = "依据：README.md 的 detect → track → window → infer → aggregate；infer.py JSON 输出；api/app.py 路由。"
    draw.text((60, 420), note, fill=pil_color(MUTED), font=body_font)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def save_state_flow(path: Path) -> None:
    img = Image.new("RGB", (1500, 660), pil_color(BG))
    draw = ImageDraw.Draw(img)
    title_font = load_font(34, True)
    font = load_font(22, True)
    body = load_font(17)
    draw.text((60, 40), "状态推理流程：先汇总行为，再按规则评分与解释", fill=pil_color(INK), font=title_font)
    boxes = [
        ("行为事件", "label / duration"),
        ("特征工程", "count + ratio"),
        ("四状态评分", "positive / negative"),
        ("硬触发/阻断", "trigger / block"),
        ("输出解释", "reasons + evidence"),
    ]
    coords = [(80, 180), (365, 180), (650, 180), (935, 180), (1220, 180)]
    for idx, ((t, b), (x, y)) in enumerate(zip(boxes, coords)):
        c = [PRIMARY, PRIMARY_2, ACCENT, WARNING, ERROR][idx]
        draw_card(draw, (x, y, x + 210, y + 145), fill="FFFFFF", outline=c, radius=18, width=3)
        draw.text((x + 24, y + 32), t, fill=pil_color(INK), font=font)
        draw.text((x + 24, y + 84), b, fill=pil_color(MUTED), font=body)
        if idx < len(coords) - 1:
            draw_arrow(draw, (x + 218, y + 72), (coords[idx + 1][0] - 12, y + 72), color=PRIMARY)
    states = [
        ("active_engaged", "高参与", ACCENT),
        ("passive_engaged", "正常参与", PRIMARY),
        ("suspected_distracted", "疑似分心", WARNING),
        ("suspected_fatigued", "疑似困倦", ERROR),
    ]
    draw.text((80, 400), "当前四类代理状态", fill=pil_color(INK), font=font)
    for i, (en, zh, color) in enumerate(states):
        x = 80 + i * 350
        draw.rounded_rectangle((x, 455, x + 305, 545), radius=16, fill=pil_color("FFFFFF"), outline=pil_color(color), width=3)
        draw.text((x + 22, 475), zh, fill=pil_color(color), font=font)
        draw.text((x + 22, 512), en, fill=pil_color(MUTED), font=body)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def save_dual_track(path: Path) -> None:
    img = Image.new("RGB", (1500, 680), pil_color(BG))
    draw = ImageDraw.Draw(img)
    title = load_font(34, True)
    font = load_font(24, True)
    body = load_font(18)
    small = load_font(16)
    draw.text((60, 42), "规则与模型双轨：当前可解释路径 + 当前模型代码路径", fill=pil_color(INK), font=title)
    draw_card(draw, (80, 150, 700, 550), fill="FFFFFF", outline=PRIMARY, radius=24, width=3)
    draw_card(draw, (800, 150, 1420, 550), fill="FFFFFF", outline=ACCENT, radius=24, width=3)
    draw.text((120, 190), "规则轨：ProxyStateEngine", fill=pil_color(PRIMARY), font=font)
    rule_lines = [
        "输入：时间窗内行为事件",
        "特征：duration / count / ratio",
        "规则：positive_features、hard_triggers、hard_blocks",
        "输出：state_scores、reasons、evidence",
    ]
    for i, line in enumerate(rule_lines):
        draw.text((130, 250 + i * 52), "• " + line, fill=pil_color(INK if i == 0 else MUTED), font=body)
    draw.text((120, 480), "已接入 API fallback 路径", fill=pil_color(PRIMARY), font=small)
    draw.text((840, 190), "模型轨：CSL-PMNet", fill=pil_color(ACCENT), font=font)
    model_lines = [
        "ActionSequenceEncoder",
        "TemporalMemoryEncoder",
        "LearnablePrototypeBank",
        "多任务头：micro / semantic / state / trend",
    ]
    for i, line in enumerate(model_lines):
        draw.text((850, 250 + i * 52), "• " + line, fill=pil_color(INK if i == 0 else MUTED), font=body)
    draw.text((840, 480), "已存在模型与融合工具；是否采用取决于 checkpoint/eval_report", fill=pil_color(ACCENT), font=small)
    draw_arrow(draw, (700, 350), (800, 350), color=PRIMARY_2, width=5)
    draw.text((705, 315), "同一行为窗口", fill=pil_color(MUTED), font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def save_explainability_panel(path: Path) -> None:
    img = Image.new("RGB", (1500, 760), pil_color(BG))
    draw = ImageDraw.Draw(img)
    title = load_font(34, True)
    font = load_font(23, True)
    mono = load_font(18)
    small = load_font(16)
    draw.text((60, 38), "可解释性字段：每个判断都能追溯到行为证据", fill=pil_color(INK), font=title)
    left = {
        "student_id": 12,
        "time_window": "00:02:10-00:02:30",
        "detected_behaviors": ["lookup", "turn_head", "write"],
        "behavior_counts": {"turn_head": 3, "lookup": 1, "write": 1},
        "state": "suspected_distracted",
        "confidence": 0.95,
    }
    right = {
        "state_scores": {
            "active_engaged": -0.30,
            "passive_engaged": 0.06,
            "suspected_distracted": 1.20,
            "suspected_fatigued": 0.37,
        },
        "triggered_rules": {
            "suspected_distracted": [
                "+turn_head_count*0.2=>0.600",
                "hard_trigger turn_head_count>=3",
            ]
        },
        "reasons": [
            "selected suspected_distracted (score=1.200)",
            "key evidence: turn_head_count and action_switches",
        ],
    }
    draw_card(draw, (70, 120, 720, 665), fill="FFFFFF", outline=PRIMARY, radius=22, width=3)
    draw_card(draw, (780, 120, 1430, 665), fill="FFFFFF", outline=ACCENT, radius=22, width=3)
    draw.text((110, 155), "输入与一级汇总", fill=pil_color(PRIMARY), font=font)
    draw.text((820, 155), "规则评分与原因", fill=pil_color(ACCENT), font=font)
    left_text = json.dumps(left, ensure_ascii=False, indent=2)
    right_text = json.dumps(right, ensure_ascii=False, indent=2)
    for i, line in enumerate(left_text.splitlines()):
        draw.text((110, 210 + i * 28), line, fill=pil_color(INK if i < 2 else MUTED), font=mono)
    for i, line in enumerate(right_text.splitlines()):
        draw.text((820, 210 + i * 28), line, fill=pil_color(INK if "suspected_distracted" in line else MUTED), font=mono)
    draw.text((80, 705), "真实依据：examples/infer_single.json + api/app.py 返回字段 + 当前规则引擎输出。", fill=pil_color(MUTED), font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def save_api_panel(path: Path) -> None:
    img = Image.new("RGB", (1500, 680), pil_color(BG))
    draw = ImageDraw.Draw(img)
    title = load_font(34, True)
    font = load_font(24, True)
    body = load_font(18)
    draw.text((60, 42), "当前可用教师侧输出：API + 可解释报告数据", fill=pil_color(INK), font=title)
    routes = [
        ("/health", "服务状态检查", PRIMARY),
        ("/infer", "单学生单时间窗推理", ACCENT),
        ("/infer/batch", "多条记录批量推理", PRIMARY_2),
        ("/aggregate/timeline", "时间窗状态分布与提示", WARNING),
        ("/rules", "查看当前规则摘要", ERROR),
    ]
    for i, (route, desc, color) in enumerate(routes):
        x = 80 + (i % 3) * 455
        y = 150 + (i // 3) * 210
        draw_card(draw, (x, y, x + 390, y + 145), fill="FFFFFF", outline=color, radius=18, width=3)
        draw.text((x + 28, y + 32), route, fill=pil_color(color), font=font)
        draw.text((x + 28, y + 86), desc, fill=pil_color(MUTED), font=body)
    fields = "输出字段：state、confidence、state_scores、normalized_features、triggered_rules、blocked_rules、reasons、evidence"
    draw.text((80, 570), fields, fill=pil_color(INK), font=body)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def save_metrics_chart(path: Path) -> None:
    metrics_path = ROOT / "runs" / "detect" / "local_scb_hf_once" / "evaluation" / "per_class_metrics.csv"
    rows: list[dict[str, str]] = []
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    img = Image.new("RGB", (1500, 720), pil_color(BG))
    draw = ImageDraw.Draw(img)
    title = load_font(34, True)
    font = load_font(20, True)
    small = load_font(15)
    draw.text((60, 38), "一次本地 YOLO 检测评估证据：指标仍偏低，不能夸大效果", fill=pil_color(INK), font=title)
    chart_x, chart_y, chart_w, chart_h = 100, 140, 1260, 400
    draw.line((chart_x, chart_y + chart_h, chart_x + chart_w, chart_y + chart_h), fill=pil_color(LINE), width=2)
    draw.line((chart_x, chart_y, chart_x, chart_y + chart_h), fill=pil_color(LINE), width=2)
    if rows:
        bar_gap = 30
        group_w = (chart_w - bar_gap * (len(rows) + 1)) // len(rows)
        for i, row in enumerate(rows):
            cls = row.get("Class", "")
            p = float(row.get("Precision", 0) or 0)
            r = float(row.get("Recall", 0) or 0)
            x = chart_x + bar_gap + i * (group_w + bar_gap)
            bw = max(group_w // 2 - 5, 18)
            ph = int(p * chart_h)
            rh = int(r * chart_h)
            draw.rectangle((x, chart_y + chart_h - ph, x + bw, chart_y + chart_h), fill=pil_color(PRIMARY))
            draw.rectangle((x + bw + 8, chart_y + chart_h - rh, x + bw * 2 + 8, chart_y + chart_h), fill=pil_color(ACCENT))
            draw.text((x, chart_y + chart_h + 16), cls, fill=pil_color(MUTED), font=small)
            draw.text((x, chart_y + chart_h - ph - 24), f"{p:.2f}", fill=pil_color(PRIMARY), font=small)
            draw.text((x + bw + 8, chart_y + chart_h - rh - 24), f"{r:.2f}", fill=pil_color(ACCENT), font=small)
    draw.rectangle((980, 590, 1005, 615), fill=pil_color(PRIMARY))
    draw.text((1015, 587), "Precision", fill=pil_color(MUTED), font=small)
    draw.rectangle((1120, 590, 1145, 615), fill=pil_color(ACCENT))
    draw.text((1155, 587), "Recall", fill=pil_color(MUTED), font=small)
    draw.text((100, 615), "来源：runs/detect/local_scb_hf_once/evaluation/per_class_metrics.csv", fill=pil_color(MUTED), font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def add_text(
    shape,
    text: str,
    size: int = 20,
    color: str = INK,
    bold: bool = False,
    align: PP_ALIGN | None = None,
) -> None:
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = text
    if align is not None:
        p.alignment = align
    run = p.runs[0] if p.runs else p.add_run()
    run.font.name = "Microsoft YaHei"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)


def set_paragraph_font(paragraph, size: int, color: str = INK, bold: bool = False) -> None:
    for run in paragraph.runs:
        run.font.name = "Microsoft YaHei"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    box = slide.shapes.add_textbox(Cm(0.8), Cm(0.55), Cm(24.0), Cm(1.05))
    add_text(box, title, size=28, color=INK, bold=True)
    if subtitle:
        sub = slide.shapes.add_textbox(Cm(0.85), Cm(1.55), Cm(23.0), Cm(0.55))
        add_text(sub, subtitle, size=12, color=MUTED)
    line = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Cm(0.85), Cm(2.23), Cm(2.2), Cm(0.08))
    line.fill.solid()
    line.fill.fore_color.rgb = rgb(PRIMARY)
    line.line.fill.background()


def add_footer(slide, page_no: int, evidence: str) -> None:
    shape = slide.shapes.add_textbox(Cm(0.85), Cm(13.9), Cm(23.7), Cm(0.45))
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = f"{page_no:02d}  |  依据：{evidence}"
    set_paragraph_font(p, 8, MUTED)


def add_chip(slide, x, y, text: str, color: str = PRIMARY, width=3.2) -> None:
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, x, y, Cm(width), Cm(0.65))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb("EFF6FF")
    shape.line.color.rgb = rgb(color)
    shape.line.width = Pt(1.2)
    add_text(shape, text, size=10, color=color, bold=True, align=PP_ALIGN.CENTER)
    shape.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE


def add_bullet_card(slide, x, y, w, h, title: str, bullets: list[str], color: str = PRIMARY) -> None:
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, x, y, w, h)
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(PANEL)
    shape.line.color.rgb = rgb(LINE)
    shape.line.width = Pt(1)
    title_box = slide.shapes.add_textbox(x + Cm(0.35), y + Cm(0.28), w - Cm(0.7), Cm(0.55))
    add_text(title_box, title, size=14, color=color, bold=True)
    body = slide.shapes.add_textbox(x + Cm(0.36), y + Cm(0.95), w - Cm(0.72), h - Cm(1.1))
    tf = body.text_frame
    tf.clear()
    for idx, item in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.space_after = Pt(4)
        set_paragraph_font(p, 11, INK if idx == 0 else MUTED)


def add_flow_pills(slide, x, y, labels: list[str], colors: list[str]) -> None:
    item_w = Cm(3.25)
    gap = Cm(0.28)
    for i, label in enumerate(labels):
        sx = x + i * (item_w + gap)
        pill = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, sx, y, item_w, Cm(1.05))
        pill.fill.solid()
        pill.fill.fore_color.rgb = rgb("FFFFFF")
        pill.line.color.rgb = rgb(colors[i % len(colors)])
        pill.line.width = Pt(1.5)
        add_text(pill, label, size=11, color=colors[i % len(colors)], bold=True, align=PP_ALIGN.CENTER)
        pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        if i < len(labels) - 1:
            arrow = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW, sx + item_w - Cm(0.02), y + Cm(0.32), gap + Cm(0.18), Cm(0.42))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = rgb(LINE)
            arrow.line.fill.background()


def add_image(slide, path: Path, x, y, w=None, h=None) -> None:
    if w is not None and h is not None:
        slide.shapes.add_picture(str(path), x, y, width=w, height=h)
    elif w is not None:
        slide.shapes.add_picture(str(path), x, y, width=w)
    elif h is not None:
        slide.shapes.add_picture(str(path), x, y, height=h)
    else:
        slide.shapes.add_picture(str(path), x, y)


def style_slide(slide) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = rgb(BG)
    top = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Cm(0), Cm(0), Cm(25.4), Cm(0.12))
    top.fill.solid()
    top.fill.fore_color.rgb = rgb(PRIMARY)
    top.line.fill.background()


def build_slide_specs() -> list[dict[str, object]]:
    return [
        {
            "title": "AIseeing：课堂行为识别与可解释学习状态分析系统",
            "core": [
                "一句话定位：通过视觉行为识别和状态推理，辅助教师理解课堂参与信号。",
                "当前仓库重点：YOLO 行为检测、规则式代理状态推理、FastAPI 接口、CSL-PMNet 模型代码。",
                "答辩口径：系统输出教学辅助提示，不把学生行为简化成心理判断或惩罚性评分。",
            ],
            "layout": "标题页：左侧项目定位，右侧三层标签云与主流程。",
            "visual": "项目定位卡片 + 行为→状态→解释流程。",
            "evidence": "README.md；DELIVERY.md；api/app.py",
            "focus": "先立边界：这是课堂信号理解工具，不是学生监控系统。",
        },
        {
            "title": "问题背景：课堂状态难以持续、客观、可解释地观察",
            "core": [
                "教师很难在课堂中持续观察全班每个学生的细微信号。",
                "单帧行为不能直接等于学习状态，需要时间窗内的行为证据。",
                "只给“专注度分数”不可解释，答辩更应强调依据链。",
                "系统应帮助教师发现课堂信号，而不是替代教师判断。",
            ],
            "layout": "三张问题卡片：观察压力、状态误读、解释缺失。",
            "visual": "问题卡片 + 从单帧到时间窗的小流程。",
            "evidence": "DELIVERY.md 1.1；README.md 设计目标",
            "focus": "说明项目为什么采用行为证据链，而不是黑盒评分。",
        },
        {
            "title": "项目目标：辅助教师发现课堂信号，而不是监控学生",
            "core": [
                "不输出惩罚性排名或纪律评分。",
                "不做身份监控；当前 API 使用 student_id 作为时间窗记录编号。",
                "不直接判断心理状态，只推理可观察行为对应的代理状态。",
                "输出“状态 + 置信度 + 原因 + 证据”，便于教师复核。",
            ],
            "layout": "边界声明页：左侧“做什么”，右侧“不做什么”。",
            "visual": "双栏原则卡片。",
            "evidence": "README.md 设计目标；models/proxy_head.py；api/app.py",
            "focus": "回应伦理风险：系统是教学辅助工具，教师保留解释权。",
        },
        {
            "title": "总体架构：从视频输入到可解释状态输出",
            "core": [
                "当前链路：视频/图片 → YOLOv8 检测 → 行为序列 → 时间窗聚合 → 状态推理 → API 输出。",
                "`infer.py` 输出稳定检测 JSON：class_id、class_name、label、confidence、bbox_xyxy。",
                "`api/app.py` 提供 /infer、/infer/batch、/aggregate/timeline、/rules。",
                "`ProxyStateEngine` 是当前 API 已接入的解释性推理路径。",
            ],
            "layout": "横向流程图 + 证据文件脚注。",
            "visual": "architecture_flow.png。",
            "evidence": "README.md；infer.py；api/app.py；models/proxy_head.py",
            "focus": "展示端到端闭环，但只展示仓库当前已存在的路径。",
        },
        {
            "title": "技术栈与模块分工：当前仓库已实现的部分",
            "core": [
                "后端接口：FastAPI、Pydantic、PyYAML、pytest。",
                "视觉流程：Ultralytics YOLOv8、OpenCV、训练/推理脚本。",
                "模型代码：PyTorch、CSL-PMNet、行为序列编码、时序记忆、多任务头。",
                "当前未包含：DESIGN.md、src/services/dashboard.ts、Vue 前端目录。",
            ],
            "layout": "四象限模块分工，最后一格写当前边界。",
            "visual": "技术栈卡片。",
            "evidence": "requirements.txt；api/app.py；models/csl_pmnet.py；仓库文件扫描",
            "focus": "诚实区分已实现模块和不存在文件，避免答辩被追问击穿。",
        },
        {
            "title": "行为识别层：先识别课堂行为，不直接判断“专注度”",
            "core": [
                "当前统一行为标签包含 read、write、lookup、raise_hand、turn_head、stand、discuss、sleep、phone、head_down 等。",
                "SCB-HF YOLO 子集当前使用 6 类：raise_hand、read、write、discuss、head_down、turn_head。",
                "检测输出字段包含 label、confidence、bbox_xyxy。",
                "行为只是可观察证据，不等于学习心理状态。",
            ],
            "layout": "左侧检测样例图，右侧标签与输出字段。",
            "visual": "runs/detect/local_scb_hf_once/val_batch0_pred.jpg。",
            "evidence": "data/action_ontology.json；README.md；infer.py；本地 runs/detect 输出",
            "focus": "把行为识别和状态推理拆开讲，避免“模型看出心理”的误解。",
        },
        {
            "title": "状态推理层：ProxyStateEngine 的可解释规则判断",
            "core": [
                "四类代理状态：active_engaged、passive_engaged、suspected_distracted、suspected_fatigued。",
                "规则文件定义 positive_features、negative_features、min_score、hard_triggers、hard_blocks。",
                "同一时间窗内按行为时长、次数与比例计算特征。",
                "当规则竞争接近或信号冲突时，reasons 会保留解释说明。",
            ],
            "layout": "流程图 + 四状态卡片。",
            "visual": "state_inference_flow.png。",
            "evidence": "rules/proxy_rules.yaml；models/proxy_head.py；README.md",
            "focus": "强调可解释规则：不是黑盒判断，能看到触发和阻断条件。",
        },
        {
            "title": "可解释性设计：每个判断都能追溯到证据",
            "core": [
                "API 返回 state_scores，展示四类状态得分。",
                "normalized_features 展示时间窗归一化后的行为比例。",
                "triggered_rules 与 blocked_rules 记录规则触发/阻断。",
                "reasons 与 evidence 用于复核“为什么这样判断”。",
            ],
            "layout": "左右 JSON 面板：输入汇总与规则解释。",
            "visual": "explainability_panel.png。",
            "evidence": "api/app.py；models/proxy_head.py；examples/infer_single.json",
            "focus": "这页是答辩核心卖点：可解释而非只给分。",
        },
        {
            "title": "当前可用输出：API 与可解释报告数据",
            "core": [
                "当前仓库没有已实现 Web Dashboard，因此本页只展示可运行 API 输出。",
                "/infer：单条行为序列推理；/infer/batch：批量推理。",
                "/aggregate/timeline：同一学生多个时间窗状态分布与提示。",
                "/rules：返回状态列表、监测特征、行为到状态映射。",
            ],
            "layout": "接口卡片 + 输出字段条。",
            "visual": "api_panel.png。",
            "evidence": "api/app.py；tests/test_api.py；DELIVERY.md 当前限制",
            "focus": "把“教师端展示”改成当前真实交付：API 可解释数据层。",
        },
        {
            "title": "CSL-PMNet：仓库中已存在的时序多任务模型代码",
            "core": [
                "模型由 ActionSequenceEncoder、TemporalMemoryEncoder、LearnablePrototypeBank 和多任务头组成。",
                "输入包含 action_ids、durations、confidences、mask。",
                "输出包含 micro、semantic、state、trend、prototype logits 与 sequence_embedding。",
                "`tools/fuse_yolo_csl_pmnet.py` 可将跟踪检测帧聚合为 CSL-PMNet action windows。",
            ],
            "layout": "规则轨与模型轨双栏图。",
            "visual": "dual_track.png。",
            "evidence": "models/csl_pmnet.py；models/model_outputs.py；tools/fuse_yolo_csl_pmnet.py",
            "focus": "说明模型代码真实存在，但不夸大其线上效果。",
        },
        {
            "title": "数据与训练现状：已有流程与一次本地评估证据",
            "core": [
                "TRAINING_SUMMARY.md 记录：youku_frames_v2 2,520 帧可用但需标注；SAV 339 视频需提取与标注；SCB-dataset 原始状态需下载。",
                "当前仓库已有 data/scb_hf_yolo 数据与 local_scb_hf_once 检测训练输出。",
                "一次本地评估：Precision 0.1443、Recall 0.2894、mAP50 0.1226、mAP50-95 0.0679。",
                "这些指标说明流程已跑通，但效果仍处早期验证阶段，不能宣称成熟可用。",
            ],
            "layout": "左侧数据现状，右侧指标柱状图。",
            "visual": "metrics_chart.png。",
            "evidence": "TRAINING_SUMMARY.md；runs/detect/local_scb_hf_once/evaluation/evaluation_report.md",
            "focus": "诚实汇报训练现状：有证据、有不足，不虚构精度。",
        },
        {
            "title": "创新点与当前边界：答辩结论",
            "core": [
                "创新点一：行为证据链，把视觉检测结果转成可复核的状态依据。",
                "创新点二：规则/模型双轨，当前 API 使用可解释规则，模型代码支持时序多任务表达。",
                "创新点三：输出字段面向教学复核，而不是惩罚性评分。",
                "当前边界：未包含 DESIGN.md 与 Vue Dashboard；真实课堂标注、持续评估、隐私流程仍未形成完整闭环。",
            ],
            "layout": "三创新点 + 当前边界底栏。",
            "visual": "结论卡片。",
            "evidence": "README.md；DELIVERY.md；仓库文件扫描；evaluation_report.md",
            "focus": "收束答辩：亮点明确，边界坦诚。",
        },
    ]


def create_visual_assets() -> dict[str, Path]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "architecture": ASSET_DIR / "architecture_flow.png",
        "state": ASSET_DIR / "state_inference_flow.png",
        "dual": ASSET_DIR / "dual_track.png",
        "explain": ASSET_DIR / "explainability_panel.png",
        "api": ASSET_DIR / "api_panel.png",
        "metrics": ASSET_DIR / "metrics_chart.png",
    }
    save_architecture_flow(paths["architecture"])
    save_state_flow(paths["state"])
    save_dual_track(paths["dual"])
    save_explainability_panel(paths["explain"])
    save_api_panel(paths["api"])
    save_metrics_chart(paths["metrics"])
    return paths


def add_slide_content(prs: Presentation, specs: list[dict[str, object]], assets: dict[str, Path]) -> None:
    blank = prs.slide_layouts[6]
    for idx, spec in enumerate(specs, start=1):
        slide = prs.slides.add_slide(blank)
        style_slide(slide)
        title = str(spec["title"])
        evidence = str(spec["evidence"])
        if idx == 1:
            hero = slide.shapes.add_textbox(Cm(0.95), Cm(1.35), Cm(15.6), Cm(1.6))
            add_text(hero, title, size=32, color=INK, bold=True)
            loc = slide.shapes.add_textbox(Cm(1.0), Cm(3.05), Cm(14.5), Cm(0.9))
            add_text(loc, "通过视觉行为识别和状态推理，辅助教师理解课堂参与情况", size=18, color=PRIMARY, bold=True)
            add_flow_pills(
                slide,
                Cm(1.0),
                Cm(4.25),
                ["行为检测", "时间窗聚合", "状态推理", "可解释输出"],
                [PRIMARY, PRIMARY_2, ACCENT, WARNING],
            )
            add_bullet_card(
                slide,
                Cm(1.0),
                Cm(6.0),
                Cm(10.8),
                Cm(3.2),
                "答辩定位",
                [
                    "不是监控学生，而是辅助教师发现课堂信号",
                    "不直接判断心理，只基于可观察行为推理代理状态",
                    "所有判断附带原因、评分与证据字段",
                ],
                PRIMARY,
            )
            add_bullet_card(
                slide,
                Cm(12.35),
                Cm(6.0),
                Cm(10.8),
                Cm(3.2),
                "当前仓库内容",
                [
                    "YOLOv8 检测训练与推理脚本",
                    "ProxyStateEngine 规则式状态引擎",
                    "FastAPI 推理接口与测试",
                    "CSL-PMNet 时序多任务模型代码",
                ],
                ACCENT,
            )
            add_chip(slide, Cm(18.4), Cm(1.2), "AIseeing", PRIMARY, width=3.0)
            add_chip(slide, Cm(18.4), Cm(2.0), "MVP答辩", ACCENT, width=3.0)
            add_chip(slide, Cm(18.4), Cm(2.8), "课堂信号理解", PRIMARY_2, width=4.2)
        else:
            add_title(slide, title)
            core = list(spec["core"])  # type: ignore[arg-type]
            if idx == 2:
                cards = [
                    ("观察压力", core[0], PRIMARY),
                    ("状态误读", core[1], WARNING),
                    ("解释缺失", core[2], ERROR),
                ]
                for i, (t, b, c) in enumerate(cards):
                    add_bullet_card(slide, Cm(1.0 + i * 7.9), Cm(3.1), Cm(7.0), Cm(3.6), t, [b], c)
                add_flow_pills(slide, Cm(3.4), Cm(8.5), ["单帧行为", "时间窗证据", "代理状态", "教师复核"], [PRIMARY, PRIMARY_2, ACCENT, WARNING])
                add_bullet_card(slide, Cm(4.1), Cm(10.2), Cm(17.2), Cm(2.1), "本项目的回答", [core[3]], ACCENT)
            elif idx == 3:
                add_bullet_card(slide, Cm(1.0), Cm(3.0), Cm(10.8), Cm(6.8), "系统做什么", [core[3], "用行为标签和规则推理帮助教师复核课堂信号", "以 evidence/reasons 保留判断依据"], ACCENT)
                add_bullet_card(slide, Cm(12.5), Cm(3.0), Cm(10.8), Cm(6.8), "系统不做什么", [core[0], core[1], core[2]], ERROR)
                add_flow_pills(slide, Cm(4.5), Cm(10.9), ["可观察行为", "代理状态", "教师解释权"], [PRIMARY, ACCENT, WARNING])
            elif idx == 4:
                add_image(slide, assets["architecture"], Cm(0.95), Cm(2.75), w=Cm(23.5), h=Cm(9.7))
            elif idx == 5:
                quadrants = [
                    ("后端接口", [core[0], "`api/app.py` 提供 /infer 等路由"], PRIMARY),
                    ("视觉流程", [core[1], "`infer.py` 输出检测 JSON"], PRIMARY_2),
                    ("模型代码", [core[2], "`models/csl_pmnet.py` 组合多任务头"], ACCENT),
                    ("当前边界", [core[3], "本版 PPT 不展示已实现 Dashboard"], WARNING),
                ]
                for i, (t, b, c) in enumerate(quadrants):
                    x = Cm(1.0 + (i % 2) * 11.7)
                    y = Cm(2.9 + (i // 2) * 4.4)
                    add_bullet_card(slide, x, y, Cm(10.8), Cm(3.65), t, b, c)
            elif idx == 6:
                sample = ROOT / "runs" / "detect" / "local_scb_hf_once" / "val_batch0_pred.jpg"
                if sample.exists():
                    add_image(slide, sample, Cm(0.9), Cm(2.8), w=Cm(14.0), h=Cm(6.0))
                add_bullet_card(slide, Cm(15.4), Cm(2.8), Cm(8.2), Cm(6.0), "行为识别输出", core[:4], PRIMARY)
                add_flow_pills(slide, Cm(1.2), Cm(9.55), ["label", "confidence", "bbox_xyxy", "JSON"], [PRIMARY, ACCENT, WARNING, PRIMARY_2])
                add_bullet_card(slide, Cm(1.2), Cm(10.75), Cm(22.4), Cm(1.65), "答辩话术提醒", ["检测的是可观察行为，不是学生心理状态。"], ERROR)
            elif idx == 7:
                add_image(slide, assets["state"], Cm(0.95), Cm(2.65), w=Cm(23.5), h=Cm(10.35))
            elif idx == 8:
                add_image(slide, assets["explain"], Cm(0.95), Cm(2.55), w=Cm(23.5), h=Cm(10.8))
            elif idx == 9:
                add_image(slide, assets["api"], Cm(0.95), Cm(2.8), w=Cm(23.5), h=Cm(10.2))
            elif idx == 10:
                add_image(slide, assets["dual"], Cm(0.95), Cm(2.65), w=Cm(23.5), h=Cm(10.65))
            elif idx == 11:
                add_bullet_card(slide, Cm(0.95), Cm(2.75), Cm(8.8), Cm(8.9), "数据与训练现状", core[:2] + [core[3]], WARNING)
                add_image(slide, assets["metrics"], Cm(10.1), Cm(2.75), w=Cm(14.2), h=Cm(6.85))
                add_bullet_card(slide, Cm(10.1), Cm(10.05), Cm(14.2), Cm(1.85), "当前评估值", [core[2]], PRIMARY)
            elif idx == 12:
                add_bullet_card(slide, Cm(1.0), Cm(2.9), Cm(7.2), Cm(5.0), "创新点 1", [core[0]], PRIMARY)
                add_bullet_card(slide, Cm(9.1), Cm(2.9), Cm(7.2), Cm(5.0), "创新点 2", [core[1]], ACCENT)
                add_bullet_card(slide, Cm(17.2), Cm(2.9), Cm(7.2), Cm(5.0), "创新点 3", [core[2]], PRIMARY_2)
                add_bullet_card(slide, Cm(1.0), Cm(9.0), Cm(23.4), Cm(2.7), "当前边界", [core[3]], WARNING)
                closing = slide.shapes.add_textbox(Cm(1.2), Cm(12.0), Cm(23.0), Cm(0.75))
                add_text(closing, "结论：AIseeing 当前已形成“行为识别证据 → 可解释状态推理 → API 输出”的答辩闭环。", size=17, color=INK, bold=True, align=PP_ALIGN.CENTER)
        add_footer(slide, idx, evidence)


def build_markdown(specs: list[dict[str, object]], assets: dict[str, Path]) -> str:
    style = dedent(
        f"""
        # AIseeing：课堂行为识别与可解释学习状态分析系统答辩材料

        ## 第一部分：PPT 总体风格说明

        - 风格定位：科技感、教育科技、浅色背景，突出“辅助教师理解课堂信号”。
        - 主色：#{PRIMARY} / #{PRIMARY_2}；强调色：#{ACCENT}；警告色：#{WARNING}；错误色：#{ERROR}。
        - 版式原则：每页 3-5 个核心点；优先流程图、卡片、状态图、证据面板。
        - 答辩边界：不把系统说成监控学生；不说模型直接判断心理；只基于行为证据推理代理状态。
        - 重要仓库事实：当前未发现 DESIGN.md、src/services/dashboard.ts 或 Vue 前端目录，因此 PPT 不展示已完成 Dashboard。

        """
    ).strip()
    section2 = ["\n## 第二部分：12 页 PPT 完整内容\n"]
    section3 = ["\n## 第三部分：每页答辩讲稿\n"]
    scripts = slide_scripts()
    for idx, spec in enumerate(specs, start=1):
        section2.append(f"### 第 {idx} 页：{spec['title']}\n")
        section2.append("**页面核心文案**\n")
        for item in spec["core"]:  # type: ignore[index]
            section2.append(f"- {item}\n")
        section2.append(f"\n**推荐页面布局**：{spec['layout']}\n\n")
        section2.append(f"**推荐配图或图表**：{spec['visual']}\n\n")
        section2.append(f"**需要引用的项目文件依据**：{spec['evidence']}\n\n")
        section2.append(f"**该页想表达的答辩重点**：{spec['focus']}\n\n")
        section3.append(f"### 第 {idx} 页讲稿\n\n{scripts[idx - 1]}\n\n")
    section4 = "\n## 第四部分：3 分钟答辩稿\n\n" + three_minute_script() + "\n"
    section5 = "\n## 第五部分：5 分钟答辩稿\n\n" + five_minute_script() + "\n"
    section6 = "\n## 第六部分：老师可能提问与回答\n\n" + qa_section() + "\n"
    section7 = "\n## 第七部分：项目局限与改进方向\n\n" + limitations_section() + "\n"
    section8 = (
        "\n## 第八部分：已生成文件\n\n"
        f"- PPTX：`{PPTX_PATH}`\n"
        f"- 完整内容 Markdown：`{MD_PATH}`\n"
        f"- 图示素材目录：`{ASSET_DIR}`\n"
        f"- 架构流程图：`{assets['architecture']}`\n"
        f"- 状态推理流程图：`{assets['state']}`\n"
        f"- 规则与模型双轨图：`{assets['dual']}`\n"
    )
    return "\n".join([style, *section2, *section3, section4, section5, section6, section7, section8])


def slide_scripts() -> list[str]:
    return [
        "各位老师好，我们的项目叫 AIseeing，定位是课堂行为识别与可解释学习状态分析系统。这里我先强调边界：它不是用来监控学生，也不是给学生做惩罚性打分，而是把课堂中的可观察行为整理成教师可以复核的课堂信号。当前仓库已经形成行为检测、规则推理、API 输出和 CSL-PMNet 模型代码四个部分。",
        "这个项目要解决的核心问题，是课堂观察很难同时做到持续、客观和可解释。教师在讲课时很难持续关注全班每个学生；同时，一个单帧行为也不能直接等同于学习状态。所以我们没有做一个黑盒专注度分数，而是把行为放到时间窗里，用证据链说明为什么得到某个代理状态。",
        "我们的目标是辅助教师发现课堂信号，而不是监控学生。系统当前输出的是行为、状态、置信度和原因，教师可以据此复核课堂情况。我们不会说系统直接判断学生心理，也不会把结果用于惩罚性排序。API 里的 student_id 是记录编号，用来组织时间窗数据，不代表系统做身份监控。",
        "整体架构可以从左到右理解：输入是课堂图片或视频帧，YOLOv8 负责检测可观察行为，随后按学生和时间窗形成行为序列，再交给 ProxyStateEngine 做规则推理。最终通过 FastAPI 输出状态、置信度和解释字段。README 中也明确写了 detect、track、window、infer、aggregate 这条链路。",
        "从模块分工看，后端是 FastAPI、Pydantic、PyYAML 和 pytest；视觉部分使用 Ultralytics YOLOv8 和 OpenCV；模型代码使用 PyTorch，包含 CSL-PMNet。这里我也如实说明，当前仓库没有 DESIGN.md，也没有 Vue 前端目录或 src/services/dashboard.ts，所以本版答辩不把 Dashboard 作为已完成模块展示。",
        "行为识别层只识别可观察行为，比如阅读、书写、举手、讨论、低头、扭头等。这里展示的是仓库 runs 目录里的真实 YOLO 输出样例，可以看到检测框、类别和置信度。我们强调，行为标签只是证据，不等于学生心理状态，后面还需要时间窗和规则推理。",
        "状态推理层由 ProxyStateEngine 完成。规则文件中定义了 active_engaged、passive_engaged、suspected_distracted、suspected_fatigued 四类代理状态。每个状态都有正向特征、负向特征、最小分数、硬触发和硬阻断条件，所以它不是单一 if-else，而是带解释的评分规则。",
        "可解释性是这个项目最重要的答辩点。API 返回的不只是 state，还包括 state_scores、normalized_features、triggered_rules、blocked_rules、reasons 和 evidence。比如示例输入里 turn_head 出现 3 次，规则会记录 turn_head_count 的触发原因，最终说明为什么判断为 suspected_distracted。",
        "由于当前仓库还没有前端 Dashboard，本页展示当前真实可用的输出层：FastAPI 接口。/infer 支持单条推理，/infer/batch 支持批量记录，/aggregate/timeline 汇总时间窗状态分布，/rules 返回当前规则摘要。这些接口就是当前答辩可展示的教师侧数据能力。",
        "CSL-PMNet 是仓库中已经存在的 PyTorch 模型代码。它把行为序列编码器、时序记忆编码器、可学习原型库和多任务头组合起来，输出微行为、语义行为、课堂状态和趋势等 logits。我们不会夸大它的实际效果，只说明它在代码层面已经实现，并且有 fuse 工具把检测帧聚合成模型窗口。",
        "训练现状要诚实说明。TRAINING_SUMMARY 里写到 Youku 帧和 SAV 视频仍需要标注；仓库中也有本地 SCB-HF YOLO 数据和一次 local_scb_hf_once 训练评估。这个评估的 precision、recall 和 mAP 都还比较低，说明流程已经跑通，但不能宣称已经达到成熟课堂应用效果。",
        "最后总结一下创新点：第一是行为证据链，第二是规则与模型双轨，第三是教师可复核的解释输出。当前边界也很清楚：仓库还没有前端 Dashboard，真实课堂标注、持续评估和隐私流程也没有形成完整闭环。因此本项目当前最适合被表述为一个可解释课堂行为分析原型，而不是成熟商用系统。",
    ]


def three_minute_script() -> str:
    return dedent(
        """
        各位老师好，我们的项目是 AIseeing：课堂行为识别与可解释学习状态分析系统。它的定位不是监控学生，也不是给学生做惩罚性评分，而是通过视觉行为识别和状态推理，辅助教师理解课堂参与信号。

        这个项目的出发点是：教师在课堂上很难持续观察全班每个学生，而且单个行为并不能直接等于学习状态。如果系统只输出一个“专注度分数”，老师也很难知道这个分数从何而来。因此我们采用两阶段设计：第一阶段先识别可观察行为，比如阅读、书写、举手、讨论、扭头、低头等；第二阶段再把时间窗内的行为证据交给规则引擎，推理出代理状态。

        当前仓库已经实现了 YOLOv8 行为检测流程、ProxyStateEngine 规则式状态推理、FastAPI 接口，以及 CSL-PMNet 时序多任务模型代码。FastAPI 中的 /infer 可以返回 state、confidence、state_scores、normalized_features、triggered_rules、blocked_rules、reasons 和 evidence。也就是说，系统不仅告诉我们当前状态是什么，还告诉我们为什么这样判断。

        以示例输入为例，同一时间窗内 turn_head 出现 3 次，同时有 lookup 和 write，规则引擎会计算行为次数、持续时长和比例，最后输出 suspected_distracted，并在 triggered_rules 和 reasons 中保留触发依据。这个过程强调的是可观察证据，而不是直接判断学生心理。

        关于训练现状，我们也如实说明：仓库中已有 SCB-HF YOLO 数据和一次本地训练评估，流程已经跑通，但 precision、recall、mAP 仍偏低；Youku 帧和 SAV 视频也仍涉及标注工作。因此当前项目更准确的定位是一个可解释课堂行为分析原型，而不是成熟的真实课堂应用系统。

        总结来说，AIseeing 的创新点在于：行为证据链、规则/模型双轨，以及面向教师复核的解释输出。它帮助教师理解课堂信号，同时保留教师的最终判断权。谢谢各位老师。
        """
    ).strip()


def five_minute_script() -> str:
    return dedent(
        """
        各位老师好，我们汇报的项目是 AIseeing：课堂行为识别与可解释学习状态分析系统。项目的核心定位是：通过视觉行为识别和状态推理，辅助教师理解课堂参与情况。这里先明确边界：它不是学生监控系统，也不直接判断学生心理，更不是惩罚性评分工具。

        我们选择这个题目，是因为传统课堂观察存在三个困难。第一，教师很难在讲课同时持续观察全班每个学生；第二，单帧行为不能直接等于学习状态，比如低头可能是在书写，也可能是困倦；第三，单一专注度分数很难解释，不利于教师复核。所以我们的设计目标不是输出一个黑盒分数，而是输出“可观察行为、代理状态、判断依据”。

        系统当前链路可以概括为六步：视频或图片输入，YOLOv8 检测行为，形成学生行为序列，按时间窗聚合，规则引擎推理代理状态，最后通过 FastAPI 输出。infer.py 中检测 JSON 包含 class_id、class_name、label、confidence 和 bbox_xyxy；api/app.py 中提供 /infer、/infer/batch、/aggregate/timeline 和 /rules 接口。

        在行为识别层，系统只识别可观察行为。项目的统一标签体系包含 read、write、lookup、raise_hand、turn_head、stand、discuss、sleep、phone、head_down 等；当前 SCB-HF YOLO 子集使用 raise_hand、read、write、discuss、head_down、turn_head 六类。这些行为本身并不等于学习状态，而是后续推理的证据。

        状态推理层由 ProxyStateEngine 完成。规则文件 proxy_rules.yaml 定义四类代理状态：active_engaged、passive_engaged、suspected_distracted、suspected_fatigued。每个状态都有 positive_features、negative_features、min_score、hard_triggers 和 hard_blocks。比如 turn_head_count 大于等于 3 会触发 suspected_distracted 的硬触发条件；phone_ratio 或 sleep_ratio 也会影响状态评分。

        可解释性是我们项目的核心。API 返回字段中有 state_scores，能看到四类状态的得分；normalized_features 能看到行为比例；triggered_rules 和 blocked_rules 能看到规则触发与阻断；reasons 和 evidence 能解释最终结论。以示例输入为例，turn_head 出现三次，系统输出 suspected_distracted，同时给出“turn_head_count 和 action_switches 是关键证据”的原因。

        代码层面，仓库还包含 CSL-PMNet 模型。这个模型由行为序列编码器、时序记忆编码器、可学习原型库和多任务头组成，输出微行为、语义行为、课堂状态和趋势。我们在答辩中不会夸大它的效果，只说明它是当前仓库已经实现的模型代码路径；如果没有可信 checkpoint，当前 API 仍以规则引擎作为解释性推理路径。

        最后说明训练现状。TRAINING_SUMMARY 显示，Youku 帧和 SAV 视频仍需要标注；仓库中已有 SCB-HF YOLO 数据和一次 local_scb_hf_once 训练输出。本地评估指标 precision 约 0.1443，recall 约 0.2894，mAP50 约 0.1226，说明流程已经跑通，但效果还处在早期验证阶段，不能宣称成熟部署。

        总结来看，本项目的创新点是行为证据链、规则与模型双轨、教师友好的解释字段，以及从检测到 API 的闭环原型。当前边界是仓库没有已实现的 Web Dashboard，真实课堂标注、持续评估和隐私流程也没有完整闭环。我们认为 AIseeing 当前最适合定位为一个可解释课堂行为分析原型。谢谢各位老师。
        """
    ).strip()


def qa_section() -> str:
    return dedent(
        """
        **Q1：这个系统是不是在监控学生？**  
        A：不是。我们的答辩口径是辅助教师理解课堂信号。系统当前处理的是行为事件和时间窗状态，不做惩罚性排名，也不直接给学生贴心理标签。

        **Q2：为什么不直接输出专注度分数？**  
        A：单一分数不可解释，也容易被误用。当前设计输出行为、状态、置信度、规则触发原因和证据字段，方便教师复核。

        **Q3：系统能判断学生心理状态吗？**  
        A：不能，也不这样表述。系统只能识别可观察行为，再通过规则或模型推理“代理状态”，例如疑似分心或疑似困倦。

        **Q4：Dashboard 做完了吗？**  
        A：当前仓库没有 Vue 前端目录，也没有 `src/services/dashboard.ts`，所以本次答辩不把 Dashboard 作为已完成内容展示。当前可展示的是 FastAPI 可解释数据输出。

        **Q5：模型效果怎么样？**  
        A：仓库中有一次本地 YOLO 检测评估证据，Precision 0.1443、Recall 0.2894、mAP50 0.1226，指标仍偏低。因此我们只说流程跑通，不夸大为成熟效果。

        **Q6：规则是不是太主观？**  
        A：规则确实依赖人工设定，这是当前边界。但优势是可解释、可调试，适合原型阶段。仓库中也有 CSL-PMNet 模型代码，用于表达时序和多任务建模能力。

        **Q7：如果行为检测错了，状态推理会不会错？**  
        A：会，所以 API 保留 confidence、triggered_rules、evidence 等字段，目的就是让教师和开发者复核。状态推理不应被当成不可质疑的最终结论。

        **Q8：隐私如何处理？**  
        A：当前仓库还没有完整隐私流程。本次答辩会明确这是当前边界；系统定位上也应避免身份监控和惩罚性用途。
        """
    ).strip()


def limitations_section() -> str:
    return dedent(
        """
        - 当前仓库未包含 DESIGN.md、Vue 前端目录或 `src/services/dashboard.ts`，因此不展示已实现 Dashboard。
        - 数据标注仍是瓶颈：TRAINING_SUMMARY.md 记录 Youku 帧与 SAV 视频仍需要标注或提取后标注。
        - 当前本地检测评估指标偏低，只能说明流程跑通，不能说明真实课堂效果成熟。
        - 状态推理当前主要依赖规则，规则的合理性需要更多真实课堂标注与教师反馈验证。
        - 真实课堂隐私边界、授权机制、数据留存策略当前未形成完整工程闭环。
        - CSL-PMNet 模型代码已存在，但答辩中不应把它表述为已经完成充分真实评估的部署模型。
        """
    ).strip()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assets = create_visual_assets()
    specs = build_slide_specs()
    prs = Presentation()
    prs.slide_width = Cm(25.4)
    prs.slide_height = Cm(14.288)
    # Remove default empty slide if any layout added one in this environment.
    while len(prs.slides) > 0:
        r_id = prs.slides._sldIdLst[0].rId
        prs.part.drop_rel(r_id)
        del prs.slides._sldIdLst[0]
    add_slide_content(prs, specs, assets)
    prs.core_properties.title = "AIseeing：课堂行为识别与可解释学习状态分析系统"
    prs.core_properties.subject = "项目答辩 PPT"
    prs.core_properties.author = "AIseeing Project"
    prs.save(PPTX_PATH)
    MD_PATH.write_text(build_markdown(specs, assets), encoding="utf-8")
    print(json.dumps({
        "pptx": str(PPTX_PATH),
        "markdown": str(MD_PATH),
        "assets": str(ASSET_DIR),
        "slides": len(prs.slides),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
