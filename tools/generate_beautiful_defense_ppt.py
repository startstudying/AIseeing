"""Generate a polished visual-first defense PPT for AIseeing.

The deck is intentionally rendered as full-slide PNGs and then assembled into a
PPTX. This gives a consistent defense-presentation look close to the provided
reference images, while keeping the content grounded in the current repository.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pptx import Presentation
from pptx.util import Inches


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "defense_ppt_beautiful"
SLIDE_DIR = OUT_DIR / "slides"
PPTX_PATH = ROOT / "AIseeing_课堂行为识别答辩PPT_修正版.pptx"
MD_PATH = ROOT / "AIseeing_课堂行为识别答辩PPT_修正版讲稿.md"
SCHOOL_MARK_PATH = OUT_DIR / "school_mark.png"

W, H = 1920, 1080
NAV_H = 84

PRIMARY = "#0B63F6"
PRIMARY_DARK = "#07164A"
TEAL = "#10B8B3"
GREEN = "#10B981"
ORANGE = "#F59E0B"
RED = "#F97316"
PURPLE = "#7C3AED"
MUTED = "#50617D"
LINE = "#C7DCFA"
SOFT = "#EEF6FF"
WHITE = "#FFFFFF"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


F_TITLE = font(58, True)
F_HUGE = font(78, True)
F_SUB = font(27, False)
F_CARD_TITLE = font(30, True)
F_BODY = font(23, False)
F_BODY_B = font(23, True)
F_SMALL = font(18, False)
F_SMALL_B = font(18, True)
F_MONO = font(24, False)


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.strip("#")
    return tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))


def rounded(draw: ImageDraw.ImageDraw, box, r=24, fill=WHITE, outline=LINE, width=2):
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def shadow_card(img: Image.Image, box, r=24, fill=WHITE, outline=LINE, width=2):
    x1, y1, x2, y2 = box
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle((x1 + 6, y1 + 10, x2 + 6, y2 + 10), radius=r, fill=(45, 100, 180, 32))
    shadow = shadow.filter(ImageFilter.GaussianBlur(12))
    img.alpha_composite(shadow)
    draw = ImageDraw.Draw(img)
    rounded(draw, box, r=r, fill=fill, outline=outline, width=width)


def text(draw: ImageDraw.ImageDraw, xy, s: str, fnt, fill=PRIMARY_DARK, anchor=None, align="left"):
    draw.text(xy, s, font=fnt, fill=fill, anchor=anchor, align=align)


def wrap(draw: ImageDraw.ImageDraw, s: str, fnt, width: int) -> list[str]:
    lines: list[str] = []
    for para in s.split("\n"):
        cur = ""
        for ch in para:
            test = cur + ch
            if draw.textbbox((0, 0), test, font=fnt)[2] <= width or not cur:
                cur = test
            else:
                lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
    return lines


def para(draw, x, y, s, fnt=F_BODY, fill=MUTED, width=700, line_h=36):
    for i, line in enumerate(wrap(draw, s, fnt, width)):
        text(draw, (x, y + i * line_h), line, fnt, fill)


def arrow(draw, start, end, color=PRIMARY, width=9):
    draw.line([start, end], fill=color, width=width)
    x1, y1 = start
    x2, y2 = end
    ang = math.atan2(y2 - y1, x2 - x1)
    head = 20
    pts = [
        (x2, y2),
        (x2 - head * math.cos(ang - 0.45), y2 - head * math.sin(ang - 0.45)),
        (x2 - head * math.cos(ang + 0.45), y2 - head * math.sin(ang + 0.45)),
    ]
    draw.polygon(pts, fill=color)


def icon_circle(draw, cx, cy, label, color=PRIMARY, r=30):
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    text(draw, (cx, cy), label, font(22, True), WHITE, anchor="mm")


def draw_school_mark(img: Image.Image, draw: ImageDraw.ImageDraw) -> None:
    if SCHOOL_MARK_PATH.exists():
        mark = Image.open(SCHOOL_MARK_PATH).convert("RGBA")
        mark.thumbnail((600, 95))
        img.alpha_composite(mark, (W - mark.width - 62, 32))
        return
    # Fallback: text-only school mark, no fake empty logo.
    text(draw, (1450, 44), "广东第二师范学院", font(42, True), "#2F7D2E")
    text(draw, (1452, 96), "GUANGDONG UNIVERSITY OF EDUCATION", font(18, True), "#2F7D2E")


def prepare_school_mark() -> None:
    if SCHOOL_MARK_PATH.exists():
        return
    candidates = [
        Path(r"C:\Users\wonderful\AppData\Local\Temp\codex-clipboard-0060f9ef-0e5c-4d47-8c6b-f76e792a240f.png"),
        Path(r"C:\Users\wonderful\AppData\Local\Temp\codex-clipboard-5532b847-3915-4410-95f1-7e8ba6aeb15a.png"),
        Path(r"C:\Users\wonderful\AppData\Local\Temp\codex-clipboard-f8cb2cdd-acc9-4633-8ffe-1f87379ff5a3.png"),
    ]
    for p in candidates:
        if not p.exists():
            continue
        src = Image.open(p).convert("RGBA")
        w, h = src.size
        # The reference pages place the school mark in the upper-right region.
        crop = src.crop((int(w * 0.72), int(h * 0.02), int(w * 0.985), int(h * 0.14)))
        crop.save(SCHOOL_MARK_PATH)
        return


def eye_badge(draw: ImageDraw.ImageDraw, cx: int, cy: int, color=PRIMARY) -> None:
    draw.ellipse((cx - 24, cy - 24, cx + 24, cy + 24), fill=color)
    draw.ellipse((cx - 11, cy - 7, cx + 11, cy + 7), outline=WHITE, width=2)
    draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=WHITE)


def base(title: str, subtitle: str = "", section: str | None = None) -> Image.Image:
    img = Image.new("RGBA", (W, H), "#F7FBFF")
    draw = ImageDraw.Draw(img)
    # soft diagonal bands
    draw.polygon([(0, 0), (W, 0), (W, 120), (980, 225), (0, 355)], fill="#EFF7FF")
    draw.polygon([(1450, 0), (W, 0), (W, 460), (1620, 360)], fill="#EAF4FF")
    # grid and circuit dots
    for x in range(900, W, 54):
        draw.line((x, 0, x, 315), fill="#E4F0FF", width=1)
    for y in range(0, 330, 54):
        draw.line((760, y, W, y), fill="#E4F0FF", width=1)
    for i in range(6):
        for j in range(5):
            draw.ellipse((18 + i * 22, 18 + j * 22, 23 + i * 22, 23 + j * 22), fill="#75AFFF")
    draw.line((54, 130, 54, 230), fill=PRIMARY, width=2)
    draw.ellipse((48, 124, 60, 136), outline=PRIMARY, width=4)
    if section:
        rounded(draw, (40, 50, 226, 108), r=10, fill="#E5F0FF", outline="#D7E7FF", width=1)
        text(draw, (72, 66), section, font(26, True), PRIMARY)
        title_y = 138
    else:
        title_y = 76
    text(draw, (100, title_y), title, F_TITLE, PRIMARY_DARK)
    if subtitle:
        eye_badge(draw, 115, title_y + 126)
        text(draw, (156, title_y + 110), subtitle, F_SUB, PRIMARY_DARK)
    draw_school_mark(img, draw)
    nav(draw)
    return img


def nav(draw: ImageDraw.ImageDraw):
    y = H - NAV_H
    draw.rectangle((0, y, W, H), fill=PRIMARY)
    draw.rectangle((1180, y, W, H), fill=TEAL)
    items = ["计算机视觉", "行为识别", "状态推理", "可解释性", "教学赋能"]
    icons = ["01", "02", "03", "04", "05"]
    x = 120
    for i, item in enumerate(items):
        text(draw, (x, y + 42), icons[i], font(21, True), WHITE, anchor="mm")
        text(draw, (x + 46, y + 28), item, font(22, False), WHITE)
        if i < len(items) - 1:
            draw.line((x + 205, y + 20, x + 205, y + 64), fill="#A8CEFF", width=2)
        x += 260
    text(draw, (1432, y + 29), "AIseeing - 让课堂被看见，让学习可理解", font(24, False), WHITE)


def pill(draw, box, s, color=PRIMARY, fill=None, fnt=F_SMALL_B):
    fill = fill or color
    rounded(draw, box, r=12, fill=fill, outline=fill, width=1)
    text(draw, ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), s, fnt, WHITE, anchor="mm")


def slide1() -> Image.Image:
    img = base("", "")
    draw = ImageDraw.Draw(img)
    text(draw, (110, 110), "AIseeing", F_HUGE, PRIMARY)
    text(draw, (392, 110), "", F_HUGE, PRIMARY)
    text(draw, (112, 222), "课堂行为识别与可解释学习状态分析系统", font(56, True), PRIMARY_DARK)
    eye_badge(draw, 139, 347, PRIMARY)
    text(draw, (196, 331), "通过视觉行为识别和状态推理，辅助教师理解课堂参与情况", font(28, True), PRIMARY_DARK)
    # classroom-like left panel
    shadow_card(img, (70, 430, 780, 930), r=22, fill="#EAF4FF", outline="#B7D6FF")
    draw.rectangle((70, 430, 780, 930), fill="#DDEEFF")
    for i in range(5):
        x = 170 + i * 105
        draw.rounded_rectangle((x, 730, x + 52, 850), radius=18, fill="#103B78")
        draw.ellipse((x + 9, 685, x + 43, 719), fill="#143E7A")
    draw.rounded_rectangle((312, 520, 710, 658), radius=8, outline="#1E64D9", width=6, fill="#F8FBFF")
    text(draw, (355, 552), "课堂画面", F_BODY_B, PRIMARY_DARK)
    # detection boxes
    labels = [("专注听讲", 90, 725, PRIMARY), ("记笔记", 230, 700, GREEN), ("举手提问", 417, 672, ORANGE), ("注意走神", 578, 704, PRIMARY), ("低头沉浸", 672, 704, GREEN)]
    for lab, x, y, c in labels:
        draw.rounded_rectangle((x, y, x + 120, y + 118), radius=8, outline=c, width=3)
        pill(draw, (x, y - 32, x + 112, y), lab, c)
    # four workflow cards
    steps = [
        ("01", "视觉行为识别", "多模态视觉感知\n检测与行为分类", "01"),
        ("02", "行为序列", "构建时间序列\n行为时序建模", "02"),
        ("03", "状态推理", "学习状态推理\n可解释状态估计", "03"),
        ("04", "教师反馈", "可视化反馈与建议\n教学决策支持", "04"),
    ]
    sx = 910
    for i, (num, t, b, ic) in enumerate(steps):
        x = sx + i * 255
        shadow_card(img, (x, 312, x + 220, 522), r=18, fill="#F9FCFF", outline="#BBD7FF")
        icon_circle(draw, x + 40, 342, num, PRIMARY if i != 1 else GREEN, 22)
        text(draw, (x + 64, 326), t, F_SMALL_B, PRIMARY if i != 1 else GREEN)
        icon_circle(draw, x + 110, 392, ic, TEAL if i in (1, 2) else PRIMARY, 34)
        para(draw, x + 35, 454, b, F_SMALL, PRIMARY_DARK, 160, 25)
        if i < 3:
            arrow(draw, (x + 220, 415), (x + 252, 415), "#6EB4FF", 7)
    # dashboard preview
    shadow_card(img, (810, 570, 1880, 900), r=20, fill=WHITE, outline="#D3E5FF")
    draw.line((1110, 590, 1110, 880), fill="#D9E7FA", width=2)
    draw.line((1515, 590, 1515, 880), fill="#D9E7FA", width=2)
    text(draw, (842, 606), "课堂学习状态分布", F_SMALL_B, PRIMARY_DARK)
    draw.pieslice((840, 662, 1015, 837), 0, 165, fill=PRIMARY)
    draw.pieslice((840, 662, 1015, 837), 165, 270, fill=GREEN)
    draw.pieslice((840, 662, 1015, 837), 270, 330, fill=ORANGE)
    draw.pieslice((840, 662, 1015, 837), 330, 360, fill=RED)
    draw.ellipse((888, 710, 967, 789), fill=WHITE)
    text(draw, (1028, 680), "专注投入 46%\n一般参与 28%\n低度参与 16%\n分心走神 8%", F_SMALL, PRIMARY_DARK)
    text(draw, (1136, 606), "状态趋势（全班）", F_SMALL_B, PRIMARY_DARK)
    for k, c in enumerate([PRIMARY, GREEN, ORANGE, RED]):
        pts = []
        for i in range(10):
            pts.append((1140 + i * 34, 700 + k * 34 + int(math.sin(i * 1.3 + k) * 18)))
        draw.line(pts, fill=c, width=4)
    text(draw, (1544, 606), "证据链（可解释性）", F_SMALL_B, PRIMARY_DARK)
    for i, (n, msg) in enumerate([("1", "检测到学生面部朝向前方"), ("2", "识别为举手提问行为"), ("3", "屏幕内容曲线进入视野")]):
        icon_circle(draw, 1570, 670 + i * 72, n, PRIMARY if i == 0 else GREEN if i == 1 else TEAL, 22)
        text(draw, (1610, 655 + i * 72), msg, F_SMALL, PRIMARY_DARK)
    return img


def slide2() -> Image.Image:
    img = base("课堂状态难以持续、客观、可解释地观察", "", "研究背景与问题分析")
    draw = ImageDraw.Draw(img)
    cards = [
        ("01", "观察压力", "教师很难同时持续观察全班学生的细微信号。", "人眼注意力有限，难以全面兼顾。"),
        ("02", "状态误读", "单帧行为不能直接等于学习状态。", "低头可能是写字，也可能是困倦。"),
        ("03", "解释缺失", "只给“专注度分数”无法说明判断依据。", "缺少可解释证据，难以让教师信任与采纳。"),
    ]
    for i, (num, title, body, warn) in enumerate(cards):
        x = 56 + i * 610
        shadow_card(img, (x, 262, x + 580, 842), r=26, fill=WHITE, outline="#D4E7FF")
        icon_circle(draw, x + 58, 318, num, PRIMARY, 31)
        text(draw, (x + 105, 294), title, F_CARD_TITLE, PRIMARY)
        draw.line((x + 34, 364, x + 548, 364), fill="#D9E7FA", width=2)
        para(draw, x + 38, 392, body, F_BODY, PRIMARY_DARK, 500, 36)
        if i == 0:
            draw.rectangle((x + 85, 560, x + 145, 735), fill="#E7F1FF")
            draw.ellipse((x + 95, 510, x + 135, 550), fill=PRIMARY_DARK)
            for r in range(4):
                for c in range(5):
                    sx, sy = x + 240 + c * 66, 500 + r * 56
                    draw.rectangle((sx - 14, sy + 20, sx + 14, sy + 48), fill="#EAF2FF")
                    draw.ellipse((sx - 12, sy, sx + 12, sy + 24), fill=PRIMARY_DARK)
                    draw.line([(x + 145, 585), (sx, sy + 15)], fill="#76AFFF", width=2)
        elif i == 1:
            draw.rounded_rectangle((x + 64, 470, x + 170, 600), radius=12, outline=PRIMARY, width=3, fill="#EDF6FF")
            text(draw, (x + 117, 535), "单帧\n(t)", F_SMALL_B, PRIMARY_DARK, anchor="mm", align="center")
            arrow(draw, (x + 190, 535), (x + 260, 535))
            draw.ellipse((x + 285, 490, x + 375, 580), outline="#8CBFFF", width=3)
            text(draw, (x + 330, 535), "?", font(52, True), PRIMARY, anchor="mm")
            arrow(draw, (x + 390, 535), (x + 455, 535), GREEN)
            rounded(draw, (x + 470, 480, x + 548, 585), r=10, fill="#EFFFFA", outline=GREEN, width=3)
            text(draw, (x + 509, 620), "时间窗口", F_SMALL_B, PRIMARY_DARK, anchor="mm")
        else:
            rounded(draw, (x + 55, 510, x + 205, 670), r=14, fill="#112A56", outline="#112A56")
            text(draw, (x + 130, 548), "专注度分数", F_SMALL_B, WHITE, anchor="mm")
            text(draw, (x + 130, 610), "72", font(48, True), WHITE, anchor="mm")
            arrow(draw, (x + 230, 585), (x + 315, 585))
            rounded(draw, (x + 340, 520, x + 440, 650), r=14, fill="#F8FBFF", outline=PRIMARY, width=3)
            text(draw, (x + 390, 585), "?", font(56, True), PRIMARY, anchor="mm")
            arrow(draw, (x + 460, 585), (x + 535, 585), GREEN)
        rounded(draw, (x + 24, 760, x + 555, 820), r=14, fill="#EEF6FF", outline="#EEF6FF")
        text(draw, (x + 62, 777), "!", font(30, True), RED)
        text(draw, (x + 104, 778), warn, F_BODY_B, PRIMARY_DARK)
    rounded(draw, (58, 868, 1862, 958), r=20, fill=WHITE, outline="#D4E7FF")
    text(draw, (110, 895), "问题小结", F_CARD_TITLE, RED)
    text(draw, (396, 902), "课堂状态观察面临“看不全、看不准、说不清”三大核心难题，需要一种能够", F_BODY_B, PRIMARY_DARK)
    text(draw, (1188, 902), "持续、客观、可解释", F_BODY_B, PRIMARY)
    text(draw, (1428, 902), "地理解学习状态的方法与系统。", F_BODY_B, PRIMARY_DARK)
    return img


def slide3() -> Image.Image:
    img = base("辅助教师发现课堂信号，而不是监控学生", "以教学支持为目标，尊重学生隐私，强化教师专业判断")
    draw = ImageDraw.Draw(img)
    shadow_card(img, (48, 282, 942, 878), r=28, fill=WHITE, outline="#D7E7FF")
    shadow_card(img, (990, 282, 1862, 878), r=28, fill=WHITE, outline="#D7E7FF")
    pill(draw, (222, 294, 714, 356), "我们做什么", PRIMARY, PRIMARY)
    pill(draw, (1188, 294, 1630, 356), "我们不做什么", "#6B7280", "#6B7280")
    left = [
        ("识别可观察课堂行为", "基于可见的教学场景与行为线索，识别与参与相关的行为事件。"),
        ("聚合时间窗口内的行为证据", "在时间窗口内对行为进行统计与聚合，形成稳定的证据。"),
        ("输出代理状态、置信度、原因和证据", "输出结构化结果：代理状态、置信度、主要原因与对应证据。"),
        ("辅助教师复核课堂参与情况", "为教师提供参考与提示，支持其复核与教学决策。"),
    ]
    right = [
        ("不做惩罚性评分", "系统不用于评分、排名或惩罚性评价。"),
        ("不做身份监控", "不进行人脸识别、身份追踪或个体画像构建。"),
        ("不直接判断学生心理状态", "不推断情绪、动机或心理健康等内部状态。"),
        ("不替代教师最终判断", "所有教学决策由教师基于专业判断完成。"),
    ]
    for i, (t, b) in enumerate(left):
        y = 402 + i * 122
        icon_circle(draw, 150, y + 20, str(i + 1), PRIMARY, 34)
        text(draw, (315, y), t, F_CARD_TITLE, PRIMARY)
        para(draw, 315, y + 42, b, F_SMALL, PRIMARY_DARK, 520, 27)
        draw.line((304, y + 88, 884, y + 88), fill="#DDE9F8", width=2)
    for i, (t, b) in enumerate(right):
        y = 402 + i * 122
        icon_circle(draw, 1105, y + 20, "!", ORANGE if i in (0, 2) else "#6B7280", 34)
        text(draw, (1255, y), t, F_CARD_TITLE, PRIMARY_DARK)
        para(draw, 1255, y + 42, b, F_SMALL, PRIMARY_DARK, 520, 27)
        draw.line((1242, y + 88, 1800, y + 88), fill="#DDE9F8", width=2)
    draw.ellipse((912, 585, 1010, 683), fill="#4AA3FF")
    text(draw, (961, 634), "VS", font(38, True), WHITE, anchor="mm")
    rounded(draw, (50, 900, 1870, 980), r=22, fill="#F8FCFF", outline=TEAL, width=2)
    text(draw, (520, 928), "输出的是", F_CARD_TITLE, PRIMARY_DARK)
    text(draw, (670, 928), "教学辅助提示", F_CARD_TITLE, PRIMARY)
    text(draw, (940, 928), "，不是", F_CARD_TITLE, PRIMARY_DARK)
    text(draw, (1050, 928), "纪律处分依据", F_CARD_TITLE, TEAL)
    text(draw, (1260, 928), "。", F_CARD_TITLE, PRIMARY_DARK)
    return img


def slide4() -> Image.Image:
    img = base("从视频输入到教师端反馈", "整体系统架构：从课堂视频输入到教师端反馈的完整处理流程")
    draw = ImageDraw.Draw(img)
    steps = [
        ("01", "视频/图片\n输入", "课堂画面\n离线素材", "01"),
        ("02", "YOLOv8\n检测", "label\nconfidence\nbbox", "02"),
        ("03", "学生行为\n序列", "按学生\n与时间组织", "03"),
        ("04", "时间窗口\n聚合", "duration\ncount\nratio", "04"),
        ("05", "状态推理", "active\npassive\ndistracted\nfatigued", "05"),
        ("06", "FastAPI\n接口", "/infer\n/batch\n/timeline\n/rules", "06"),
        ("07", "教师端\n反馈", "教学辅助展示\n解释面板", "07"),
    ]
    for i, (num, title, desc, ic) in enumerate(steps):
        x = 55 + i * 255
        shadow_card(img, (x, 352, x + 210, 820), r=18, fill=WHITE, outline="#BFD9FF")
        icon_circle(draw, x + 40, 398, num, PRIMARY if i < 4 else TEAL, 22)
        text(draw, (x + 24, 450), title, font(24, True), PRIMARY_DARK)
        icon_circle(draw, x + 105, 590, ic, PRIMARY if i < 4 else TEAL, 34)
        para(draw, x + 28, 712, desc, F_SMALL, MUTED, 160, 26)
        if i < len(steps) - 1:
            arrow(draw, (x + 210, 590), (x + 248, 590), "#70B4FF", 8)
    pill(draw, (1686, 366, 1850, 420), "设计目标 / 反馈接入", TEAL, TEAL, font(15, True))
    rounded(draw, (90, 872, 1770, 948), r=12, fill="#F7FBFF", outline="#B7D6FF")
    text(draw, (152, 895), "数据与模型支撑：", F_BODY_B, PRIMARY_DARK)
    text(draw, (350, 895), "视频解码与抽帧 - 目标检测模型 YOLOv8 - 行为序列构建 - 规则与状态机配置 - 日志与监控", F_BODY, PRIMARY_DARK)
    return img


def slide5() -> Image.Image:
    img = base("技术栈与模块分工", "系统采用模块化设计，分层解耦，支持可扩展与可维护的课堂行为分析")
    draw = ImageDraw.Draw(img)
    cols = [
        ("后端 API", ["FastAPI", "Pydantic", "PyYAML", "pytest"], PRIMARY, "01"),
        ("视觉识别", ["Ultralytics YOLOv8", "OpenCV", "infer.py", "检测输出：label / confidence / bbox"], TEAL, "02"),
        ("状态推理", ["ProxyStateEngine", "rules/proxy_rules.yaml", "state_scores", "triggered_rules", "evidence"], PRIMARY, "03"),
        ("时序模型升级", ["PyTorch", "CSL-PMNet", "ActionSequenceEncoder", "TemporalMemoryEncoder", "PrototypeBank", "Multi-task Heads"], TEAL, "04"),
    ]
    for i, (title, items, color, ic) in enumerate(cols):
        x = 72 + i * 440
        shadow_card(img, (x, 258, x + 400, 878), r=20, fill=WHITE, outline="#BBD7FF")
        text(draw, (x + 200, 310), title, F_CARD_TITLE, color, anchor="mm")
        icon_circle(draw, x + 200, 440, ic, color, 48)
        draw.line((x + 36, 548, x + 364, 548), fill="#CFE2FA", width=2)
        for j, item in enumerate(items):
            y = 596 + j * 54
            rounded(draw, (x + 44, y - 22, x + 84, y + 18), r=8, fill=color, outline=color)
            text(draw, (x + 64, y - 2), str(j + 1), font(18, True), WHITE, anchor="mm")
            para(draw, x + 118, y - 16, item, F_BODY, PRIMARY_DARK, 250, 27)
    rounded(draw, (72, 904, 1848, 986), r=14, fill="#F8FCFF", outline="#B7D6FF")
    icon_circle(draw, 488, 945, "i", PRIMARY, 24)
    text(draw, (540, 930), "前端 Dashboard 当前作为设计目标展示，后续接入真实聚合数据。", F_BODY_B, PRIMARY)
    return img


def slide6() -> Image.Image:
    img = base("先识别课堂行为，而不是直接判断专注度", "通过视觉识别获取可观察的行为标签，作为理解学习状态的基础证据", "方法设计")
    draw = ImageDraw.Draw(img)
    sample = ROOT / "runs" / "detect" / "local_scb_hf_once" / "val_batch0_pred.jpg"
    shadow_card(img, (28, 310, 1180, 830), r=18, fill=WHITE, outline="#BBD7FF")
    if sample.exists():
        pic = Image.open(sample).convert("RGBA")
        pic.thumbnail((900, 485))
        img.alpha_composite(pic, (58, 340))
    else:
        draw.rectangle((58, 340, 960, 800), fill="#DDEEFF")
    # overlay sample labels
    for lab, x, y, c in [
        ("raise_hand 0.91", 64, 618, PRIMARY),
        ("read 0.86", 250, 652, GREEN),
        ("write 0.88", 435, 652, ORANGE),
        ("head_down 0.73", 620, 618, PURPLE),
        ("turn_head 0.69", 770, 652, TEAL),
        ("sleep 0.65", 64, 702, PRIMARY),
    ]:
        pill(draw, (x, y, x + 150, y + 34), lab, c)
    shadow_card(img, (948, 310, 1170, 830), r=14, fill=WHITE, outline="#D4E7FF")
    text(draw, (1008, 346), "行为标签库", F_BODY_B, PRIMARY_DARK)
    tags = [("举手", "raise_hand", PRIMARY), ("阅读", "read", GREEN), ("写字", "write", ORANGE), ("低头", "head_down", PURPLE), ("扭头", "turn_head", TEAL), ("睡觉", "sleep", PRIMARY), ("讨论", "discuss", TEAL)]
    for i, (zh, en, c) in enumerate(tags):
        y = 404 + i * 50
        rounded(draw, (982, y - 22, 1022, y + 18), r=8, fill=c, outline=c)
        text(draw, (1040, y - 14), f"{zh} {en}", F_SMALL_B, PRIMARY_DARK)
    shadow_card(img, (1200, 310, 1875, 830), r=22, fill=WHITE, outline="#BBD7FF")
    pill(draw, (1230, 346, 1510, 402), "行为识别结果（示例）", PRIMARY)
    text(draw, (1242, 456), "{", F_MONO, PRIMARY_DARK)
    code = ['"label": "write",', '"confidence": 0.88,', '"bbox_xyxy": [120, 80, 210, 260]']
    for i, line in enumerate(code):
        text(draw, (1280, 512 + i * 58), line, F_MONO, PRIMARY if i != 1 else ORANGE)
    text(draw, (1242, 704), "}", F_MONO, PRIMARY_DARK)
    rounded(draw, (28, 858, 1875, 958), r=16, fill="#F8FCFF", outline="#BBD7FF")
    icon_circle(draw, 86, 908, "i", PRIMARY, 28)
    text(draw, (140, 888), "行为标签只是", F_BODY_B, PRIMARY_DARK)
    text(draw, (300, 888), "可观察证据", F_BODY_B, PRIMARY)
    text(draw, (450, 888), "，不等于学生", F_BODY_B, PRIMARY_DARK)
    text(draw, (610, 888), "心理状态", F_BODY_B, GREEN)
    text(draw, (750, 888), "。专注度、兴趣、理解程度需要结合多模态信息与长期数据综合建模。", F_BODY, PRIMARY_DARK)
    return img


def slide7() -> Image.Image:
    img = base("ProxyStateEngine 的可解释规则判断", "基于可解释规则引擎的代理状态判定流程与证据输出")
    draw = ImageDraw.Draw(img)
    flow = [("行为事件", "采集课堂行为事件流\n如视频/操作/语音等", "01", PRIMARY), ("特征计算", "从事件流中提取并计算\n行为特征", "02", PRIMARY), ("规则评分", "基于规则字段计算\n状态得分", "03", PRIMARY), ("硬触发 / 硬阻断", "检测硬触发条件\n或硬阻断条件", "04", ORANGE), ("代理状态输出", "输出最终代理状态\n及置信度与证据", "05", TEAL)]
    for i, (t, b, ic, c) in enumerate(flow):
        x = 58 + i * 383
        shadow_card(img, (x, 220, x + 340, 360), r=14, fill=WHITE, outline=c)
        icon_circle(draw, x + 52, 273, ic, c, 26)
        text(draw, (x + 105, 246), t, F_BODY_B, c if i == 3 else PRIMARY_DARK)
        para(draw, x + 105, 282, b, F_SMALL, PRIMARY_DARK, 200, 25)
        if i < 4:
            arrow(draw, (x + 342, 290), (x + 382, 290))
    rounded(draw, (214, 390, 920, 478), r=12, fill="#F8FCFF", outline="#8CBFFF")
    for i, item in enumerate(["duration\n时长", "count\n次数", "ratio\n比例", "action_switches\n行为切换次数"]):
        rounded(draw, (238 + i * 160, 405, 360 + i * 160, 462), r=9, fill="#EFF6FF", outline="#D7E7FF")
        text(draw, (299 + i * 160, 417), item, F_SMALL_B, PRIMARY, anchor="ma", align="center")
    states = [
        ("active_engaged：主动参与", "积极参与课堂，表现良好", ["互动次数高", "专注时长长", "行为切换合理"], PRIMARY),
        ("passive_engaged：被动参与", "在场但互动较少，参与度一般", ["在场时长较长", "互动次数较少", "行为切换较少"], GREEN),
        ("suspected_distracted：疑似分心", "注意力可能分散，存在分心行为", ["分心行为占比高", "行为切换频繁", "专注时长较短"], ORANGE),
        ("suspected_fatigued：疑似疲劳", "可能出现疲劳，活跃度下降", ["长时间低活跃", "睡眠/低头信号增多", "反应延迟增加"], RED),
    ]
    for i, (t, b, bullets, c) in enumerate(states):
        x = 56 + (i % 2) * 910
        y = 530 + (i // 2) * 180
        shadow_card(img, (x, y, x + 850, y + 150), r=16, fill=WHITE, outline=c)
        text(draw, (x + 96, y + 34), t, F_BODY_B, c)
        text(draw, (x + 96, y + 72), b, F_SMALL_B, PRIMARY_DARK)
        for j, bullet in enumerate(bullets):
            text(draw, (x + 42 + j * 250, y + 112), str(j + 1) + ". " + bullet, F_SMALL, c)
    shadow_card(img, (56, 882, 900, 990), r=14, fill=WHITE, outline="#BBD7FF")
    text(draw, (95, 904), "规则字段（Rule Schema）", F_BODY_B, PRIMARY)
    text(draw, (180, 950), "positive_features   negative_features   min_score   hard_triggers   hard_blocks", F_SMALL_B, PRIMARY_DARK)
    shadow_card(img, (960, 882, 1862, 990), r=14, fill=WHITE, outline="#BBD7FF")
    text(draw, (1000, 904), "证据与输出（可解释性）", F_BODY_B, PRIMARY)
    text(draw, (1040, 950), "匹配规则: suspected_distracted - 得分: 0.62 - 主要证据: 分心占比高、切换频繁", F_SMALL_B, PRIMARY_DARK)
    return img


def slide8() -> Image.Image:
    img = base("每个判断都能追溯到证据", "API 输出的不只是状态，而是可复核的判断链条")
    draw = ImageDraw.Draw(img)
    shadow_card(img, (60, 265, 560, 808), r=18, fill=WHITE, outline="#BBD7FF")
    shadow_card(img, (610, 265, 1160, 808), r=18, fill=WHITE, outline="#BBD7FF")
    shadow_card(img, (1210, 265, 1848, 808), r=18, fill=WHITE, outline="#BBD7FF")
    text(draw, (110, 304), "输入时间窗", F_CARD_TITLE, PRIMARY)
    lines = ["student_id: 12", "time_window: 00:02:10-00:02:30", "window_seconds: 20", "", "行为事件：", "turn_head 3 次", "lookup 3.0s", "write 2.0s"]
    for i, line in enumerate(lines):
        text(draw, (112, 360 + i * 45), line, F_BODY_B if i in (0, 4) else F_BODY, PRIMARY_DARK if i < 5 else MUTED)
    text(draw, (660, 304), "状态结果", F_CARD_TITLE, PRIMARY)
    pill(draw, (660, 365, 1040, 425), "state: suspected_distracted", ORANGE)
    text(draw, (660, 480), "confidence: 0.74", F_BODY_B, PRIMARY_DARK)
    scores = [("active_engaged", 0.31, PRIMARY), ("passive_engaged", 0.45, GREEN), ("suspected_distracted", 0.82, ORANGE), ("suspected_fatigued", 0.28, RED)]
    for i, (name, val, c) in enumerate(scores):
        y = 545 + i * 55
        text(draw, (660, y), name, F_SMALL_B, PRIMARY_DARK)
        draw.rounded_rectangle((925, y + 5, 1100, y + 22), radius=8, fill="#E9F2FF")
        draw.rounded_rectangle((925, y + 5, 925 + int(val * 175), y + 22), radius=8, fill=c)
        text(draw, (1114, y - 4), f"{val:.2f}", F_SMALL, c)
    text(draw, (1260, 304), "解释字段", F_CARD_TITLE, PRIMARY)
    fields = ["normalized_features", "triggered_rules", "blocked_rules", "reasons", "evidence"]
    for i, f in enumerate(fields):
        y = 375 + i * 70
        rounded(draw, (1265, y, 1750, y + 48), r=12, fill="#F2F8FF", outline="#D7E7FF")
        icon_circle(draw, 1298, y + 24, str(i + 1), PRIMARY if i < 2 else TEAL, 19)
        text(draw, (1335, y + 12), f, F_BODY_B, PRIMARY_DARK)
    rounded(draw, (80, 860, 1820, 948), r=18, fill="#F8FCFF", outline="#BBD7FF")
    chain = ["行为识别结果", "时间窗口统计", "规则触发记录", "状态得分", "原因说明", "教师复核"]
    x = 150
    for i, item in enumerate(chain):
        pill(draw, (x, 886, x + 190, 934), item, PRIMARY if i < 4 else TEAL)
        if i < len(chain) - 1:
            arrow(draw, (x + 190, 910), (x + 240, 910), "#70B4FF", 6)
        x += 265
    return img


def slide9() -> Image.Image:
    img = base("教师端 Dashboard：把模型结果翻译成教学语言", "面向教师复核、课堂反馈和教学调整，而不是学生监控")
    draw = ImageDraw.Draw(img)
    shadow_card(img, (50, 260, 745, 858), r=20, fill=WHITE, outline="#BBD7FF")
    text(draw, (90, 300), "课堂座位画布", F_CARD_TITLE, PRIMARY_DARK)
    colors = [PRIMARY, GREEN, ORANGE, RED]
    for r in range(5):
        for c in range(6):
            x, y = 130 + c * 90, 380 + r * 80
            col = colors[(r + c) % 4] if not (r == 4 and c > 3) else "#B7C5D8"
            draw.rounded_rectangle((x, y, x + 54, y + 38), radius=9, fill=col)
            draw.ellipse((x + 17, y - 25, x + 37, y - 5), fill=col)
    text(draw, (92, 800), "蓝：专注投入  绿：一般参与  橙：低度参与  红：分心/疲劳提醒", F_SMALL, MUTED)
    shadow_card(img, (790, 260, 1250, 520), r=20, fill=WHITE, outline="#BBD7FF")
    text(draw, (830, 300), "课堂学习状态分布", F_BODY_B, PRIMARY_DARK)
    draw.pieslice((845, 350, 1020, 525), 0, 165, fill=PRIMARY)
    draw.pieslice((845, 350, 1020, 525), 165, 270, fill=GREEN)
    draw.pieslice((845, 350, 1020, 525), 270, 330, fill=ORANGE)
    draw.pieslice((845, 350, 1020, 525), 330, 360, fill=RED)
    draw.ellipse((895, 400, 970, 475), fill=WHITE)
    text(draw, (1040, 360), "专注投入 46%\n一般参与 28%\n低度参与 16%\n分心走神 8%\n缺课离开 2%", F_SMALL, PRIMARY_DARK)
    shadow_card(img, (1290, 260, 1848, 520), r=20, fill=WHITE, outline="#BBD7FF")
    text(draw, (1330, 300), "状态趋势（全班）", F_BODY_B, PRIMARY_DARK)
    for k, c in enumerate([PRIMARY, GREEN, ORANGE, RED]):
        pts = []
        for i in range(13):
            pts.append((1335 + i * 36, 390 + k * 30 + int(math.sin(i * 1.4 + k) * 18)))
        draw.line(pts, fill=c, width=4)
    shadow_card(img, (790, 555, 1250, 858), r=20, fill=WHITE, outline="#BBD7FF")
    text(draw, (830, 595), "风险预警", F_CARD_TITLE, RED)
    text(draw, (830, 660), "8 名学生处于低度参与或分心状态，", F_BODY, PRIMARY_DARK)
    text(draw, (830, 700), "建议关注互动与节奏调整。", F_BODY, PRIMARY_DARK)
    pill(draw, (1068, 775, 1210, 824), "查看详情", ORANGE)
    shadow_card(img, (1290, 555, 1848, 858), r=20, fill=WHITE, outline="#BBD7FF")
    text(draw, (1330, 595), "教学建议", F_CARD_TITLE, GREEN)
    para(draw, 1330, 660, "调整提问互动，提升学生参与度。\n结合案例讲解，强化知识点理解。", F_BODY, PRIMARY_DARK, 430, 42)
    pill(draw, (1650, 775, 1812, 824), "生成报告", GREEN)
    pill(draw, (1475, 895, 1820, 945), "当前为 Dashboard 设计目标，后续接入真实聚合数据。", TEAL)
    return img


def slide10() -> Image.Image:
    img = base("CSL-PMNet：从规则判断走向时序多任务模型", "用于建模行为序列、时序记忆、原型匹配与多任务学习状态预测")
    draw = ImageDraw.Draw(img)
    shadow_card(img, (70, 295, 410, 820), r=20, fill=WHITE, outline="#BBD7FF")
    text(draw, (130, 338), "行为窗口输入", F_CARD_TITLE, PRIMARY)
    for i, item in enumerate(["action_ids", "durations", "confidences", "mask"]):
        pill(draw, (122, 420 + i * 76, 350, 470 + i * 76), item, PRIMARY if i % 2 == 0 else TEAL)
    blocks = [
        ("ActionSequenceEncoder", "行为序列编码器"),
        ("TemporalMemoryEncoder", "时序记忆编码器"),
        ("LearnablePrototypeBank", "可学习原型库"),
        ("Multi-task Heads", "多任务预测头"),
    ]
    x = 520
    for i, (t, b) in enumerate(blocks):
        shadow_card(img, (x, 360, x + 260, 500), r=16, fill=WHITE, outline=PRIMARY if i < 2 else TEAL)
        text(draw, (x + 130, 395), t, F_SMALL_B, PRIMARY_DARK, anchor="mm")
        text(draw, (x + 130, 438), b, F_SMALL, MUTED, anchor="mm")
        if i < len(blocks) - 1:
            arrow(draw, (x + 260, 430), (x + 315, 430), "#70B4FF", 7)
        x += 335
    shadow_card(img, (520, 620, 1730, 800), r=20, fill=WHITE, outline="#BBD7FF")
    outs = [("micro_logits", "微行为"), ("semantic_logits", "语义行为"), ("state_logits", "课堂状态"), ("trend_logits", "趋势")]
    for i, (a, b) in enumerate(outs):
        pill(draw, (570 + i * 285, 665, 810 + i * 285, 715), f"{a}：{b}", [PRIMARY, GREEN, ORANGE, TEAL][i])
    text(draw, (610, 750), "补充输出：prototype_logits、sequence_embedding", F_BODY_B, PRIMARY_DARK)
    rounded(draw, (110, 878, 1810, 956), r=16, fill="#F8FCFF", outline="#BBD7FF")
    text(draw, (150, 900), "当前规则引擎提供可解释 fallback；CSL-PMNet 是时序模型升级方向，是否部署取决于 checkpoint 与 eval_report 验证结果。", F_BODY_B, PRIMARY_DARK)
    return img


def slide11() -> Image.Image:
    img = base("数据与训练现状：流程已跑通，真实评估仍需补齐", "已有数据整理与训练流程，但标注质量和真实课堂评估仍是关键工作")
    draw = ImageDraw.Draw(img)
    shadow_card(img, (60, 272, 900, 810), r=20, fill=WHITE, outline="#BBD7FF")
    text(draw, (110, 315), "当前可用数据", F_CARD_TITLE, PRIMARY)
    headers = ["数据源", "数量", "状态", "标注情况"]
    xs = [110, 385, 575, 720]
    for i, h in enumerate(headers):
        text(draw, (xs[i], 380), h, F_SMALL_B, PRIMARY_DARK)
    rows = [
        ("youku_frames_v2", "2,520 帧", "可用", "需标注"),
        ("SAV videos", "339 视频", "可用", "需提取+标注"),
        ("SCB-dataset", "本地 0 图片", "需下载", "待接入"),
    ]
    for r, row in enumerate(rows):
        y = 435 + r * 90
        draw.line((100, y - 20, 855, y - 20), fill="#E1ECFA", width=2)
        for i, val in enumerate(row):
            text(draw, (xs[i], y), val, F_SMALL_B if i == 0 else F_SMALL, PRIMARY_DARK if i != 3 else ORANGE)
    text(draw, (110, 724), "当前阶段：流程已跑通，但不能宣称成熟部署效果。", F_BODY_B, RED)
    shadow_card(img, (960, 272, 1848, 620), r=20, fill=WHITE, outline="#BBD7FF")
    text(draw, (1010, 315), "训练评估摘要", F_CARD_TITLE, PRIMARY)
    metrics = [("Precision", 0.1443, PRIMARY), ("Recall", 0.2894, GREEN), ("mAP50", 0.1226, ORANGE), ("mAP50-95", 0.0679, RED)]
    for i, (name, val, c) in enumerate(metrics):
        x = 1030 + i * 200
        draw.rounded_rectangle((x, 520 - int(val * 700), x + 80, 520), radius=8, fill=c)
        text(draw, (x + 40, 540), f"{val:.4f}", F_SMALL_B, c, anchor="mm")
        text(draw, (x + 40, 570), name, F_SMALL, PRIMARY_DARK, anchor="mm")
    shadow_card(img, (960, 660, 1848, 858), r=20, fill=WHITE, outline="#BBD7FF")
    text(draw, (1010, 700), "下一步补齐", F_CARD_TITLE, ORANGE)
    para(draw, 1010, 748, "真实课堂标注 - 可靠 checkpoint - 持续评估报告 - 隐私与授权流程", F_BODY_B, PRIMARY_DARK, 760, 42)
    rounded(draw, (100, 895, 1820, 960), r=16, fill="#F8FCFF", outline="#BBD7FF")
    text(draw, (143, 912), "结论：当前应表述为“可解释课堂行为分析原型”，而不是成熟商用系统。", F_BODY_B, PRIMARY_DARK)
    return img


def slide12() -> Image.Image:
    img = base("创新点、局限与下一步", "")
    draw = ImageDraw.Draw(img)
    innovations = [
        ("行为证据链", "从视觉检测结果转化为可复核的状态依据。", PRIMARY),
        ("规则 / 模型双轨", "当前 API 使用可解释规则，模型代码支持时序多任务表达。", GREEN),
        ("教师友好解释", "输出状态、置信度、原因与证据，服务教学复核。", TEAL),
    ]
    for i, (t, b, c) in enumerate(innovations):
        x = 72 + i * 610
        shadow_card(img, (x, 275, x + 545, 510), r=20, fill=WHITE, outline=c)
        icon_circle(draw, x + 58, 332, str(i + 1), c, 30)
        text(draw, (x + 112, 306), t, F_CARD_TITLE, c)
        para(draw, x + 112, 365, b, F_BODY, PRIMARY_DARK, 370, 36)
    shadow_card(img, (72, 575, 880, 850), r=20, fill=WHITE, outline=ORANGE)
    text(draw, (120, 618), "当前局限", F_CARD_TITLE, ORANGE)
    for i, item in enumerate(["数据标注仍需补齐", "真实课堂验证不足", "Dashboard 当前仍以设计目标展示", "隐私边界和授权流程需完善"]):
        text(draw, (140, 670 + i * 43), "- " + item, F_BODY_B, PRIMARY_DARK)
    shadow_card(img, (960, 565, 1848, 785), r=20, fill=WHITE, outline=PRIMARY)
    text(draw, (1010, 606), "下一步", F_CARD_TITLE, PRIMARY)
    nexts = ["补充真实课堂标注", "训练并验证 checkpoint", "接入真实聚合数据", "完善教师端 Dashboard", "明确隐私、授权、留存边界"]
    for i, item in enumerate(nexts):
        y = 652 + i * 32
        icon_circle(draw, 1030, y + 8, str(i + 1), PRIMARY if i < 3 else TEAL, 15)
        text(draw, (1070, y - 7), item, font(17, True), PRIMARY_DARK)
    rounded(draw, (120, 842, 1800, 925), r=18, fill="#F8FCFF", outline="#BBD7FF")
    para(draw, 220, 866, "AIseeing 的目标不是替代教师判断，而是让课堂参与信号更可见、更可解释、更便于复核。", F_BODY_B, PRIMARY_DARK, 1420, 34)
    return img


SLIDE_FUNCS = [slide1, slide2, slide3, slide4, slide5, slide6, slide7, slide8, slide9, slide10, slide11, slide12]


SCRIPTS = [
    "各位老师好，我们的项目是 AIseeing，定位是课堂行为识别与可解释学习状态分析系统。它通过视觉行为识别和状态推理，辅助教师理解课堂参与情况。",
    "项目要解决的是课堂观察难以持续、客观、可解释的问题。教师很难同时观察全班，单帧行为也不能直接等于学习状态，黑盒分数更不利于复核。",
    "所以我们的目标不是监控学生，而是辅助教师发现课堂信号。系统输出的是教学辅助提示，不做惩罚评分、身份监控或心理状态判断。",
    "整体链路是：视频或图片输入，经 YOLOv8 检测，形成学生行为序列，再按时间窗口聚合，交给 ProxyStateEngine 推理，最后通过 API 和教师端展示输出。",
    "模块分工上，后端使用 FastAPI、Pydantic、PyYAML 和 pytest；视觉识别使用 YOLOv8 和 OpenCV；状态推理使用规则引擎；时序模型升级方向是 CSL-PMNet。",
    "行为识别层只识别可观察课堂行为，例如举手、阅读、写字、低头、扭头、睡觉和讨论。这里要强调，行为标签只是证据，不等于学生心理状态。",
    "状态推理层由 ProxyStateEngine 完成。规则文件定义四类代理状态，以及正负向特征、最小分数、硬触发和硬阻断，因此每个判断都可以追溯。",
    "可解释性是项目核心。API 不只返回 state，还返回 state_scores、normalized_features、triggered_rules、blocked_rules、reasons 和 evidence。",
    "教师端 Dashboard 的目标是把模型结果翻译成教学语言，包括状态分布、座位画布、证据链和教学建议。当前这部分作为设计目标展示，后续接入真实聚合数据。",
    "CSL-PMNet 是升级方向，用行为序列编码、时序记忆、原型库和多任务头，从规则判断走向时序多任务模型。",
    "训练现状需要诚实说明：Youku 帧和 SAV 视频仍需标注，SCB 数据需要接入；本地评估指标还偏低，说明流程跑通但效果仍处于早期验证阶段。",
    "最后总结，创新点是行为证据链、规则和模型双轨，以及教师友好解释。局限是数据标注、真实课堂验证和隐私流程仍需完善。",
]


def write_markdown() -> None:
    lines = ["# AIseeing 答辩 PPT 美化版讲稿\n"]
    for i, s in enumerate(SCRIPTS, 1):
        lines.append(f"## 第 {i} 页\n\n{s}\n")
    MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def build_ppt(slide_paths: list[Path]) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    for path in slide_paths:
        slide = prs.slides.add_slide(blank)
        slide.shapes.add_picture(str(path), 0, 0, width=prs.slide_width, height=prs.slide_height)
    prs.core_properties.title = "AIseeing：课堂行为识别与可解释学习状态分析系统（修正版）"
    prs.core_properties.subject = "项目答辩 PPT"
    prs.core_properties.author = "AIseeing Project"
    prs.save(PPTX_PATH)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SLIDE_DIR.mkdir(parents=True, exist_ok=True)
    prepare_school_mark()
    slide_paths: list[Path] = []
    for i, fn in enumerate(SLIDE_FUNCS, 1):
        img = fn().convert("RGB")
        path = SLIDE_DIR / f"slide_{i:02d}.png"
        img.save(path, quality=95)
        slide_paths.append(path)
    build_ppt(slide_paths)
    write_markdown()
    shutil.copy2(PPTX_PATH, ROOT.parent / "AIseeing答辩PPT_修正版.pptx")
    shutil.copy2(MD_PATH, ROOT.parent / "AIseeing答辩讲稿_修正版.md")
    print(json.dumps({
        "pptx": str(PPTX_PATH),
        "desktop_copy": str(ROOT.parent / "AIseeing答辩PPT_修正版.pptx"),
        "markdown": str(MD_PATH),
        "slides": len(slide_paths),
        "slide_images": str(SLIDE_DIR),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
