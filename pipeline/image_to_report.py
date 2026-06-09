"""端到端流水线入口

支持三种模式：
  mock     — 使用模拟行为 JSON 直接生成状态报告
  detect   — 对图片/目录运行 YOLO 检测，再生成报告
  timeline — 对时序行为 JSON 分窗聚合，生成时间轴报告
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 允许从项目根目录导入
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.proxy_head import ProxyStateEngine
from models.behavior_tracker import BehaviorTracker, BehaviorEvent
from pipeline.report_generator import ReportGenerator


def _seconds_to_hms(total: float) -> str:
    h = int(total // 3600)
    m = int((total % 3600) // 60)
    s = int(total % 60)
    return f'{h:02d}:{m:02d}:{s:02d}'


def _window_label(start: float, end: float) -> str:
    return f'{_seconds_to_hms(start)}-{_seconds_to_hms(end)}'


# ------------------------------------------------------------------
# mock 模式
# ------------------------------------------------------------------

def run_mock(args: argparse.Namespace) -> dict:
    engine = ProxyStateEngine(args.rules)
    gen = ReportGenerator()

    payload = json.loads(Path(args.actions_json).read_text(encoding='utf-8'))
    # 支持两种输入格式：
    #   A) 单条：{"student_id": 1, "actions": [...]}
    #   B) 批量：{"records": [{"student_id": 1, "actions": [...]}, ...]}
    records = payload.get('records', [payload])

    all_reports = []
    for rec in records:
        sid = rec.get('student_id', 1)
        window_sec = rec.get('window_seconds', args.window_seconds)
        actions = rec['actions']
        decision = engine.infer(actions, window_seconds=window_sec)
        report = gen.generate(
            decision=decision,
            student_id=sid,
            time_window=rec.get('time_window', _window_label(0, window_sec)),
            window_seconds=window_sec,
        )
        all_reports.append(report)

    result = {
        'mode': 'mock',
        'total_reports': len(all_reports),
        'reports': all_reports,
    }

    if len(all_reports) > 1:
        summary = gen.generate_timeline_summary(all_reports)
        result['timeline_summary'] = summary

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[mock] 报告已保存: {args.output}')
    return result


# ------------------------------------------------------------------
# detect 模式
# ------------------------------------------------------------------

def run_detect(args: argparse.Namespace) -> dict:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print(f'[detect] 缺少 ultralytics: {exc}', file=sys.stderr)
        raise SystemExit(1)

    model = YOLO(args.weights)
    engine = ProxyStateEngine(args.rules)
    gen = ReportGenerator()
    tracker = BehaviorTracker(window_seconds=args.window_seconds)

    source = Path(args.source)
    images = []
    if source.is_dir():
        images = sorted(source.glob('*.jpg')) + sorted(source.glob('*.png')) + sorted(source.glob('*.jpeg'))
    elif source.is_file():
        images = [source]

    if not images:
        print(f'[detect] 未找到图片: {source}', file=sys.stderr)
        raise SystemExit(1)

    # 假设图片按时间顺序命名，时间戳按固定间隔递增
    interval = args.frame_interval
    for idx, img_path in enumerate(images):
        timestamp = idx * interval
        results = model(str(img_path), verbose=False)
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box in r.boxes:
                cls_name = model.names[int(box.cls.item())]
                conf = float(box.conf.item())
                if conf < args.conf:
                    continue
                # detect 模式默认单学生场景；多学生需配合 tracker_adapter
                tracker.add_detection(
                    student_id=1,
                    label=cls_name,
                    duration=interval,
                    timestamp=timestamp,
                    confidence=conf,
                )

    all_reports = []
    for sid in tracker.all_student_ids():
        for win in tracker.sliding_windows(sid, step_seconds=args.window_seconds):
            actions = win['actions']
            if not actions:
                continue
            decision = engine.infer(actions, window_seconds=args.window_seconds)
            report = gen.generate(
                decision=decision,
                student_id=sid,
                time_window=_window_label(win['start_time'], win['end_time']),
                window_seconds=args.window_seconds,
            )
            all_reports.append(report)

    result = {
        'mode': 'detect',
        'source': str(source),
        'total_reports': len(all_reports),
        'reports': all_reports,
    }
    if all_reports:
        summary = gen.generate_timeline_summary(all_reports)
        result['timeline_summary'] = summary

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[detect] 报告已保存: {args.output}')
    return result


# ------------------------------------------------------------------
# timeline 模式
# ------------------------------------------------------------------

def run_timeline(args: argparse.Namespace) -> dict:
    engine = ProxyStateEngine(args.rules)
    gen = ReportGenerator()
    tracker = BehaviorTracker(window_seconds=args.window_seconds)

    payload = json.loads(Path(args.actions_json).read_text(encoding='utf-8'))
    records = payload.get('records', payload.get('actions', []))

    # 若 records 是扁平 actions 列表，需要按 student_id 分组
    if records and 'student_id' not in records[0]:
        # 认为是单学生的 actions 列表，包装一下
        records = [{
            'student_id': 1,
            'actions': records,
            'time_window': payload.get('time_window', '00:00:00-00:00:20'),
        }]

    for rec in records:
        sid = rec.get('student_id', 1)
        for act in rec['actions']:
            tracker.add_detection(
                student_id=sid,
                label=act['label'],
                duration=act.get('duration', 0.0),
                timestamp=act.get('timestamp', 0.0),
            )

    all_reports = []
    for sid in tracker.all_student_ids():
        for win in tracker.sliding_windows(sid, step_seconds=args.window_seconds):
            actions = win['actions']
            if not actions:
                continue
            decision = engine.infer(actions, window_seconds=args.window_seconds)
            report = gen.generate(
                decision=decision,
                student_id=sid,
                time_window=_window_label(win['start_time'], win['end_time']),
                window_seconds=args.window_seconds,
            )
            all_reports.append(report)

    result = {
        'mode': 'timeline',
        'total_reports': len(all_reports),
        'reports': all_reports,
    }
    if all_reports:
        summary = gen.generate_timeline_summary(all_reports)
        result['timeline_summary'] = summary

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[timeline] 报告已保存: {args.output}')
    return result


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='课堂行为识别端到端流水线')
    sub = parser.add_subparsers(dest='mode', required=True)

    # mock
    p_mock = sub.add_parser('mock', help='使用模拟行为数据生成报告')
    p_mock.add_argument('--actions-json', type=str, required=True)
    p_mock.add_argument('--rules', type=str, default='rules/proxy_rules.yaml')
    p_mock.add_argument('--window-seconds', type=float, default=20.0)
    p_mock.add_argument('--output', type=str, default='output/report.json')

    # detect
    p_detect = sub.add_parser('detect', help='对图片运行 YOLO 检测并生成报告')
    p_detect.add_argument('--source', type=str, required=True, help='图片路径或目录')
    p_detect.add_argument('--weights', type=str, default='runs/train/classroom_merged/weights/best.pt')
    p_detect.add_argument('--rules', type=str, default='rules/proxy_rules.yaml')
    p_detect.add_argument('--window-seconds', type=float, default=20.0)
    p_detect.add_argument('--frame-interval', type=float, default=1.0, help='帧时间间隔（秒）')
    p_detect.add_argument('--conf', type=float, default=0.25)
    p_detect.add_argument('--output', type=str, default='output/report.json')

    # timeline
    p_timeline = sub.add_parser('timeline', help='对时序行为 JSON 分窗聚合生成报告')
    p_timeline.add_argument('--actions-json', type=str, required=True)
    p_timeline.add_argument('--rules', type=str, default='rules/proxy_rules.yaml')
    p_timeline.add_argument('--window-seconds', type=float, default=20.0)
    p_timeline.add_argument('--output', type=str, default='output/report.json')

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == 'mock':
        run_mock(args)
    elif args.mode == 'detect':
        run_detect(args)
    elif args.mode == 'timeline':
        run_timeline(args)


if __name__ == '__main__':
    main()
