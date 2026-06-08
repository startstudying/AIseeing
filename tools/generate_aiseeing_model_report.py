"""Generate an illustrated Chinese report for the AIseeing model project."""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(r"D:\ai seeing\AIseeing")
DESKTOP = Path.home() / "Desktop"
OUT_DIR = DESKTOP / "AIseeing模型汇报材料"
REPORT_PATH = DESKTOP / "AIseeing模型原理与项目汇报.docx"


COLORS = {
    "ink": "#17202A",
    "muted": "#586575",
    "blue": "#2F6FED",
    "teal": "#1B9A8A",
    "green": "#31A354",
    "orange": "#F28E2B",
    "red": "#E15759",
    "purple": "#7B61FF",
    "bg": "#F7F9FC",
    "card": "#FFFFFF",
    "line": "#D4DCE8",
    "soft_blue": "#EAF1FF",
    "soft_teal": "#E7F6F3",
    "soft_green": "#EAF7EE",
    "soft_orange": "#FFF3E6",
    "soft_red": "#FDECEC",
    "soft_purple": "#F0EDFF",
}


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


FONT_TITLE = load_font(42, bold=True)
FONT_H1 = load_font(32, bold=True)
FONT_H2 = load_font(24, bold=True)
FONT_BODY = load_font(20)
FONT_SMALL = load_font(16)
FONT_TINY = load_font(14)


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        candidate = current + char
        if text_size(draw, candidate, font)[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = char
    if current:
        lines.append(current)
    return lines


def rounded_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    fill: str,
    outline: str = COLORS["line"],
    radius: int = 18,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(
        xy,
        radius=radius,
        fill=hex_to_rgb(fill),
        outline=hex_to_rgb(outline),
        width=width,
    )


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    subtitle: str | None = None,
    title_font: ImageFont.ImageFont = FONT_H2,
    subtitle_font: ImageFont.ImageFont = FONT_SMALL,
    fill: str = COLORS["ink"],
) -> None:
    x1, y1, x2, y2 = box
    total_height = text_size(draw, title, title_font)[1]
    subtitle_lines: list[str] = []
    if subtitle:
        subtitle_lines = wrap_text(draw, subtitle, subtitle_font, x2 - x1 - 34)
        total_height += 10 + sum(text_size(draw, line, subtitle_font)[1] + 4 for line in subtitle_lines)
    y = y1 + (y2 - y1 - total_height) // 2
    tw, th = text_size(draw, title, title_font)
    draw.text((x1 + (x2 - x1 - tw) // 2, y), title, font=title_font, fill=hex_to_rgb(fill))
    y += th + 10
    for line in subtitle_lines:
        lw, lh = text_size(draw, line, subtitle_font)
        draw.text(
            (x1 + (x2 - x1 - lw) // 2, y),
            line,
            font=subtitle_font,
            fill=hex_to_rgb(COLORS["muted"]),
        )
        y += lh + 4


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: str = COLORS["muted"],
    width: int = 4,
) -> None:
    draw.line([start, end], fill=hex_to_rgb(color), width=width)
    sx, sy = start
    ex, ey = end
    if abs(ex - sx) >= abs(ey - sy):
        direction = 1 if ex >= sx else -1
        head = [(ex, ey), (ex - direction * 16, ey - 9), (ex - direction * 16, ey + 9)]
    else:
        direction = 1 if ey >= sy else -1
        head = [(ex, ey), (ex - 9, ey - direction * 16), (ex + 9, ey - direction * 16)]
    draw.polygon(head, fill=hex_to_rgb(color))


def save_pipeline_diagram(path: Path) -> None:
    img = Image.new("RGB", (1600, 900), hex_to_rgb(COLORS["bg"]))
    draw = ImageDraw.Draw(img)

    draw.text((70, 52), "AIseeing 端到端模型管线", font=FONT_TITLE, fill=hex_to_rgb(COLORS["ink"]))
    draw.text(
        (72, 112),
        "从课堂图像/视频到学生行为序列，再到 CSL-PMNet 的状态、趋势与语义判断",
        font=FONT_BODY,
        fill=hex_to_rgb(COLORS["muted"]),
    )

    boxes = [
        ((90, 250, 325, 440), COLORS["soft_blue"], "课堂图像/视频", "SCB-HF 数据、真实摄像头帧、抽样视频帧"),
        ((405, 250, 640, 440), COLORS["soft_teal"], "YOLOv8m 检测层", "识别 raise_hand/read/write/discuss/head_down/turn_head"),
        ((720, 250, 955, 440), COLORS["soft_green"], "跟踪与窗口聚合", "ByteTrackAdapter + BehaviorTracker 形成学生级时间窗"),
        ((1035, 250, 1270, 440), COLORS["soft_purple"], "CSL-PMNet", "动作序列编码、时序记忆、语义原型、多任务预测"),
        ((1350, 250, 1570, 440), COLORS["soft_orange"], "输出报告", "状态、趋势、证据链、课堂风险与教师反馈"),
    ]

    for box, color, title, subtitle in boxes:
        rounded_box(draw, box, color, radius=20)
        draw_centered_text(draw, box, title, subtitle, title_font=FONT_H2, subtitle_font=FONT_SMALL)

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0][2]
        y = (boxes[i][0][1] + boxes[i][0][3]) // 2
        x2 = boxes[i + 1][0][0]
        arrow(draw, (x1 + 18, y), (x2 - 18, y), COLORS["blue"])

    band_y = 585
    rounded_box(draw, (90, band_y, 1570, 770), COLORS["card"], radius=20)
    draw.text((125, band_y + 28), "当前工程落点", font=FONT_H1, fill=hex_to_rgb(COLORS["ink"]))
    items = [
        ("数据准备", "tools/prepare_scb_hf_yolo.py 统一三类 SCB-HF 子集"),
        ("检测训练", "train_detection.py 正式调用 Ultralytics 训练，Z100L 使用 batch=4"),
        ("CSL 加训", "train_csl_pmnet.py 支持 resume、early stopping、save-last"),
        ("融合推理", "tools/fuse_yolo_csl_pmnet.py 输出学生轨迹片段与 CSL 预测"),
    ]
    x = 135
    for label, value in items:
        rounded_box(draw, (x, band_y + 88, x + 335, band_y + 150), "#FFFFFF", radius=14)
        draw.text((x + 18, band_y + 103), label, font=FONT_H2, fill=hex_to_rgb(COLORS["blue"]))
        draw.text((x + 18, band_y + 138), value, font=FONT_TINY, fill=hex_to_rgb(COLORS["muted"]))
        x += 360

    img.save(path)


def save_csl_architecture(path: Path) -> None:
    img = Image.new("RGB", (1600, 980), hex_to_rgb(COLORS["bg"]))
    draw = ImageDraw.Draw(img)

    draw.text((70, 52), "CSL-PMNet 模型结构", font=FONT_TITLE, fill=hex_to_rgb(COLORS["ink"]))
    draw.text(
        (72, 112),
        "把检测层输出的行为事件转成可训练的多任务时序原型网络",
        font=FONT_BODY,
        fill=hex_to_rgb(COLORS["muted"]),
    )

    input_box = (90, 275, 370, 620)
    rounded_box(draw, input_box, COLORS["soft_blue"], radius=22)
    draw.text((125, 310), "输入窗口", font=FONT_H1, fill=hex_to_rgb(COLORS["ink"]))
    for i, line in enumerate(["action_ids", "durations", "confidences", "mask"]):
        rounded_box(draw, (125, 370 + i * 55, 335, 415 + i * 55), "#FFFFFF", radius=12)
        draw.text((145, 380 + i * 55), line, font=FONT_BODY, fill=hex_to_rgb(COLORS["blue"]))

    modules = [
        ((500, 245, 800, 370), COLORS["soft_teal"], "ActionSequenceEncoder", "行为 ID + 持续时间 + 置信度编码为 token"),
        ((500, 455, 800, 580), COLORS["soft_green"], "TemporalMemoryEncoder", "用时序记忆聚合学生行为上下文"),
        ((930, 345, 1230, 470), COLORS["soft_purple"], "LearnablePrototypeBank", "学习课堂语义原型，形成可解释匹配"),
    ]
    for box, color, title, subtitle in modules:
        rounded_box(draw, box, color, radius=20)
        draw_centered_text(draw, box, title, subtitle, FONT_H2, FONT_SMALL)

    arrow(draw, (370, 445), (500, 310), COLORS["blue"])
    arrow(draw, (650, 370), (650, 455), COLORS["teal"])
    arrow(draw, (800, 520), (930, 410), COLORS["purple"])

    head_boxes = [
        ((1330, 180, 1560, 285), COLORS["soft_red"], "micro head", "14 个微行为多标签"),
        ((1330, 335, 1560, 440), COLORS["soft_orange"], "semantic head", "5 类语义行为"),
        ((1330, 490, 1560, 595), COLORS["soft_green"], "state head", "4 类课堂状态"),
        ((1330, 645, 1560, 750), COLORS["soft_blue"], "trend head", "3 类变化趋势"),
    ]
    for box, color, title, subtitle in head_boxes:
        rounded_box(draw, box, color, radius=18)
        draw_centered_text(draw, box, title, subtitle, FONT_H2, FONT_TINY)
        arrow(draw, (1230, 410), (1330, (box[1] + box[3]) // 2), COLORS["muted"], width=3)

    rounded_box(draw, (90, 760, 1560, 910), COLORS["card"], radius=20)
    draw.text((125, 792), "关键价值", font=FONT_H1, fill=hex_to_rgb(COLORS["ink"]))
    notes = [
        "YOLO 负责看见单帧行为，CSL-PMNet 负责理解连续行为。",
        "原型库让模型不是只输出类别，而是能给出语义匹配证据。",
        "多任务头同时训练微行为、语义、状态和趋势，适合课堂汇报与预警。",
    ]
    for i, note in enumerate(notes):
        draw.ellipse((130, 848 + i * 30, 142, 860 + i * 30), fill=hex_to_rgb(COLORS["blue"]))
        draw.text((155, 840 + i * 30), note, font=FONT_BODY, fill=hex_to_rgb(COLORS["muted"]))

    img.save(path)


def save_training_loop(path: Path) -> None:
    img = Image.new("RGB", (1600, 900), hex_to_rgb(COLORS["bg"]))
    draw = ImageDraw.Draw(img)

    draw.text((70, 52), "训练、评估与融合闭环", font=FONT_TITLE, fill=hex_to_rgb(COLORS["ink"]))
    draw.text(
        (72, 112),
        "第一版先做模型和管线，不做比赛包装；训练产物留在服务器，代码与报告留在 AIseeing 工程",
        font=FONT_BODY,
        fill=hex_to_rgb(COLORS["muted"]),
    )

    steps = [
        ((120, 230, 410, 370), COLORS["soft_blue"], "SCB-HF 数据准备", "三类子集 remap 为统一 YOLO 六类"),
        ((530, 230, 820, 370), COLORS["soft_teal"], "YOLOv8m 训练", "epochs=120, imgsz=640, batch=4"),
        ((940, 230, 1230, 370), COLORS["soft_green"], "检测结果转序列", "YOLO labels / tracks -> CSL JSONL"),
        ((120, 540, 410, 680), COLORS["soft_purple"], "CSL-PMNet 加训", "从 50 轮基线 resume 到 e100 + early stopping"),
        ((530, 540, 820, 680), COLORS["soft_orange"], "融合推理", "每帧检测 -> 学生窗口 -> CSL 预测"),
        ((940, 540, 1230, 680), COLORS["soft_red"], "验收指标", "检测 mAP50 与 CSL macro-F1 双指标"),
    ]
    for box, color, title, subtitle in steps:
        rounded_box(draw, box, color, radius=20)
        draw_centered_text(draw, box, title, subtitle, FONT_H2, FONT_SMALL)

    arrow(draw, (410, 300), (530, 300), COLORS["blue"])
    arrow(draw, (820, 300), (940, 300), COLORS["blue"])
    arrow(draw, (1085, 370), (1085, 540), COLORS["green"])
    arrow(draw, (940, 610), (820, 610), COLORS["orange"])
    arrow(draw, (530, 610), (410, 610), COLORS["purple"])
    arrow(draw, (265, 540), (265, 370), COLORS["muted"])

    rounded_box(draw, (1310, 222, 1535, 688), COLORS["card"], radius=20)
    draw.text((1340, 255), "当前状态", font=FONT_H1, fill=hex_to_rgb(COLORS["ink"]))
    status = [
        ("本地测试", "已通过"),
        ("YOLO 训练", "服务器后台运行"),
        ("CSL 队列", "等待 YOLO 完成后自动加训"),
        ("融合冒烟", "已验证无 schema 错误"),
    ]
    y = 325
    for label, value in status:
        draw.text((1340, y), label, font=FONT_BODY, fill=hex_to_rgb(COLORS["muted"]))
        rounded_box(draw, (1458, y - 6, 1515, y + 28), COLORS["soft_green"], radius=10, outline=COLORS["soft_green"])
        draw.text((1468, y - 2), value[:2], font=FONT_TINY, fill=hex_to_rgb(COLORS["green"]))
        draw.text((1340, y + 32), value, font=FONT_SMALL, fill=hex_to_rgb(COLORS["ink"]))
        y += 95

    img.save(path)


def set_cell_shading(cell, color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color.lstrip("#"))
    tc_pr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False, color: str = COLORS["ink"]) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.name = "微软雅黑"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    run.font.size = Pt(10.5)
    run.font.color.rgb = RGBColor(*hex_to_rgb(color))


def set_doc_defaults(doc: Document) -> None:
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "微软雅黑"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    normal.font.size = Pt(10.5)

    for style_name, size, color in [
        ("Title", 24, COLORS["ink"]),
        ("Heading 1", 18, COLORS["blue"]),
        ("Heading 2", 14, COLORS["ink"]),
        ("Heading 3", 12, COLORS["ink"]),
    ]:
        style = styles[style_name]
        style.font.name = "微软雅黑"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(*hex_to_rgb(color))


def add_paragraph(doc: Document, text: str, style: str | None = None, bold_prefix: str | None = None):
    paragraph = doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        run = paragraph.add_run(bold_prefix)
        run.bold = True
        rest = text[len(bold_prefix) :]
        if rest:
            paragraph.add_run(rest)
    else:
        paragraph.add_run(text)
    for run in paragraph.runs:
        run.font.name = "微软雅黑"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        run.font.size = Pt(10.5)
    paragraph.paragraph_format.line_spacing = 1.25
    paragraph.paragraph_format.space_after = Pt(6)
    return paragraph


def add_bullets(doc: Document, items: Iterable[str]) -> None:
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.add_run(item)
        for run in paragraph.runs:
            run.font.name = "微软雅黑"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
            run.font.size = Pt(10.5)
        paragraph.paragraph_format.line_spacing = 1.2


def add_picture(doc: Document, image_path: Path, width_cm: float = 16.0) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Cm(width_cm))


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        set_cell_shading(hdr_cells[idx], COLORS["soft_blue"])
        set_cell_text(hdr_cells[idx], header, bold=True, color=COLORS["blue"])
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            set_cell_text(cells[idx], value)
    doc.add_paragraph()


def build_report(image_paths: dict[str, Path]) -> None:
    doc = Document()
    set_doc_defaults(doc)
    section = doc.sections[0]
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("AIseeing 第二层模型原理与项目汇报")
    run.bold = True
    run.font.name = "微软雅黑"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    run.font.size = Pt(24)
    run.font.color.rgb = RGBColor(*hex_to_rgb(COLORS["blue"]))

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("YOLO 行为检测 + CSL-PMNet 多任务时序原型网络")
    run.font.name = "微软雅黑"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(*hex_to_rgb(COLORS["muted"]))

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    today = dt.date.today().strftime("%Y-%m-%d")
    run = meta.add_run(f"生成日期：{today}    工作目录：D:\\ai seeing\\AIseeing")
    run.font.name = "微软雅黑"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(*hex_to_rgb(COLORS["muted"]))

    add_picture(doc, image_paths["pipeline"], width_cm=16.0)
    add_paragraph(
        doc,
        "本报告用于汇报 AIseeing 当前模型路线：第一层用 YOLOv8m 做课堂行为检测，第二层用 CSL-PMNet 对学生级行为序列做时序理解，最终输出课堂状态、趋势、语义行为和证据链。",
    )

    doc.add_page_break()
    doc.add_heading("1. 项目目标", level=1)
    add_paragraph(
        doc,
        "AIseeing 面向课堂视频/图像的智能分析场景，目标不是停留在单帧行为分类，而是形成“检测、跟踪、时序理解、汇报反馈”的完整模型管线。系统需要看见学生行为，也要解释行为变化对课堂状态的影响。",
    )
    add_bullets(
        doc,
        [
            "第一层：YOLOv8m 识别单帧或短视频帧中的学生行为，输出类别、位置和置信度。",
            "第二层：CSL-PMNet 汇总学生行为时间窗，学习微行为、语义行为、课堂状态和趋势。",
            "融合层：把检测结果、跟踪轨迹和 CSL-PMNet 预测合成可讲解的课堂报告。",
        ],
    )

    doc.add_heading("2. 数据与类别体系", level=1)
    add_paragraph(
        doc,
        "主数据集采用可追溯的 SCB-HF 子集，当前只混入学生行为类，不把教师行为类混入学生行为检测模型，避免语义污染。类别顺序在数据准备脚本与 data.yaml 中固定，保证 YOLO label 与后续 CSL action id 一致。",
    )
    add_table(
        doc,
        ["类别 ID", "类别名", "课堂含义", "来源子集"],
        [
            ["0", "raise_hand", "举手/主动参与", "Handrise-Read-write"],
            ["1", "read", "阅读/看书", "Handrise-Read-write"],
            ["2", "write", "书写/记笔记", "Handrise-Read-write"],
            ["3", "discuss", "讨论/交流", "Discuss"],
            ["4", "head_down", "低头/疑似分心或疲劳", "BowTurnHead"],
            ["5", "turn_head", "转头/视线偏移", "BowTurnHead"],
        ],
    )

    doc.add_heading("3. 第一层：YOLO 行为检测", level=1)
    add_paragraph(
        doc,
        "检测层负责从图像中稳定获得行为证据。当前正式训练使用 train_detection.py，而不是旧 train.py；原因是旧脚本未真正进入 model.train() 的训练路径。Z100L 显存约 5GB，首轮将 batch 从 16 调整为 4，以保证训练可跑通。",
    )
    add_bullets(
        doc,
        [
            "训练参数：yolov8m.pt，imgsz=640，epochs=120，batch=4。",
            "输出目录：/data/runs/detect/scb_behavior_yolov8m_e120。",
            "关键产物：best.pt、last.pt、PR 曲线、F1 曲线、per-class mAP。",
        ],
    )

    doc.add_heading("4. 第二层：CSL-PMNet 模型原理", level=1)
    add_picture(doc, image_paths["csl"], width_cm=16.0)
    add_paragraph(
        doc,
        "CSL-PMNet 的核心思想是：YOLO 给出“看见了什么动作”，CSL-PMNet 继续判断“这些动作连续出现意味着什么”。模型把行为标签、持续时间和置信度编码为 token，通过时序记忆形成学生级序列表示，再用可学习原型库和多任务预测头输出可解释结果。",
    )
    add_table(
        doc,
        ["模块", "工程文件", "作用"],
        [
            ["ActionSequenceEncoder", "models/action_sequence_encoder.py", "将 action_ids、durations、confidences、mask 编码为行为 token"],
            ["TemporalMemoryEncoder", "models/temporal_memory_encoder.py", "聚合时间窗内的上下文，得到 sequence_embedding"],
            ["LearnablePrototypeBank", "models/prototype_bank.py", "学习课堂语义原型，提供 prototype_logits"],
            ["Multi-task Heads", "models/multitask_heads.py", "同时输出 micro、semantic、state、trend 四类任务 logits"],
        ],
    )

    doc.add_heading("5. 输入输出接口", level=1)
    add_paragraph(
        doc,
        "CSL-PMNet 保持稳定 JSONL schema，便于从 YOLO labels 或检测跟踪结果批量构建训练样本。核心输入字段为 action_ids、durations、confidences、mask；训练目标包括 micro_target、semantic_target、state_target、trend_target。",
    )
    add_table(
        doc,
        ["输出", "含义", "汇报价值"],
        [
            ["micro_logits", "14 个微行为多标签", "解释学生动作细节，如握笔、抬头、眼神交流"],
            ["semantic_logits", "5 类语义行为", "判断专注、分心、疲劳、讨论、被动参与等语义状态"],
            ["state_logits", "4 类课堂状态", "输出主动参与、被动参与、疑似分心、疑似疲劳"],
            ["trend_logits", "3 类变化趋势", "判断状态改善、稳定或下降"],
            ["prototype_logits", "语义原型匹配", "给出模型判断背后的原型证据"],
        ],
    )

    doc.add_heading("6. 融合推理链路", level=1)
    add_paragraph(
        doc,
        "端到端融合推理遵循“检测结果 -> 跟踪轨迹 -> 行为窗口 -> CSL 预测”的顺序。融合脚本会按学生 ID 聚合同一时间窗内的行为事件，再调用 CSL-PMNet 的 predict 接口输出可读结果。",
    )
    add_bullets(
        doc,
        [
            "YOLO detections：每帧行为框、类别、置信度。",
            "ByteTrackAdapter / BehaviorTracker：形成学生级轨迹和行为时间窗。",
            "build_action_windows：将帧级结果压缩成 CSL-PMNet 可消费的 actions。",
            "CSL-PMNet predict：输出 state、state_confidence、micro_behaviors、semantic_behavior、trend、evidence。",
        ],
    )

    doc.add_heading("7. 当前训练进展", level=1)
    add_picture(doc, image_paths["training"], width_cm=16.0)
    add_paragraph(
        doc,
        "当前版本已经完成模型与管线层面的关键脚本整理。本地测试通过后，检测层正在服务器后台训练；CSL-PMNet watcher 会在检测训练完成后自动从 50 轮基线继续加训并评估。服务器账号与密码不写入报告，只记录训练状态与产物路径。",
    )
    add_table(
        doc,
        ["任务", "状态", "说明"],
        [
            ["本地单元/冒烟测试", "已通过", "pytest tests/ -q 通过，覆盖数据准备、CSL dataset、loss、forward、early stopping、融合窗口"],
            ["YOLOv8m e120", "运行中", "Z100L 显存限制下使用 batch=4，输出到 /data/runs/detect/scb_behavior_yolov8m_e120"],
            ["CSL-PMNet e100_es", "队列等待", "run_csl_after_yolo.sh 等待 YOLO 完成后自动 resume 训练"],
            ["融合冒烟", "已通过", "能生成非空行为序列并产出 JSON，不出现 schema 错误"],
        ],
    )

    doc.add_heading("8. 验收指标", level=1)
    add_table(
        doc,
        ["层级", "指标", "目标"],
        [
            ["检测层", "val mAP50", ">= 0.75"],
            ["检测层", "任一核心类别 mAP50", ">= 0.55"],
            ["CSL 层", "micro_macro_f1", ">= 0.7195，且不低于当前 50 轮基线"],
            ["CSL 层", "semantic_macro_f1", ">= 0.7673，且不低于当前 50 轮基线"],
            ["融合层", "端到端推理", "检测结果可生成非空行为序列，CSL 报告无 schema 错误"],
        ],
    )

    doc.add_heading("9. 风险与下一步", level=1)
    add_bullets(
        doc,
        [
            "风险 1：SCB 标签中可能存在重复框或越界框，Ultralytics 会自动清洗/忽略，但训练完成后仍要看 per-class 曲线。",
            "风险 2：head_down 与 turn_head 在真实课堂中容易受遮挡、角度和座位密度影响，需要重点看类别级 mAP。",
            "风险 3：CSL-PMNet 的目标是理解行为序列，不能只看 loss，需要结合 macro-F1 和融合报告可解释性共同验收。",
            "下一步：监控 YOLO 训练完成，自动启动 CSL 加训，跑评估脚本并把 best checkpoint 接入融合推理。",
        ],
    )

    doc.add_heading("10. 汇报口径", level=1)
    add_paragraph(
        doc,
        "建议对外表述为：AIseeing 采用双层视觉理解架构。第一层通过 YOLOv8m 稳定检测课堂行为，第二层通过 CSL-PMNet 对学生行为序列建模，结合时序记忆、语义原型和多任务预测，输出课堂状态、变化趋势与可解释证据链。这样既保留检测模型的实时性，也补上单帧检测无法理解连续行为语义的问题。",
    )

    doc.add_section(WD_SECTION.CONTINUOUS)
    footer = doc.sections[-1].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("AIseeing 模型汇报材料 | 生成于 D:\\ai seeing\\AIseeing")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(REPORT_PATH)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    image_paths = {
        "pipeline": OUT_DIR / "01_整体模型管线.png",
        "csl": OUT_DIR / "02_CSL-PMNet模型结构.png",
        "training": OUT_DIR / "03_训练评估融合闭环.png",
    }
    save_pipeline_diagram(image_paths["pipeline"])
    save_csl_architecture(image_paths["csl"])
    save_training_loop(image_paths["training"])
    build_report(image_paths)
    print(REPORT_PATH)
    for path in image_paths.values():
        print(path)


if __name__ == "__main__":
    main()
