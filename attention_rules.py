import argparse
import json
import glob
from pathlib import Path

# ---------------------------------------------------------------------------
# 类别 -> 专注状态映射
# ---------------------------------------------------------------------------
# 优先级（高 -> 低）：distracted > warning > focused > neutral
CLASS_STATE_MAP = {
    "read":       "focused",
    "write":      "focused",
    "lookup":     "neutral",
    "raise_hand": "focused",
    "turn_head":  "distracted",
    "stand":      "warning",
    "discuss":    "warning",
}

# 优先级顺序（索引越小优先级越高）
PRIORITY = ["distracted", "warning", "focused", "neutral"]


def infer_state(detected_classes: list[str]) -> str:
    """根据检测到的类别列表推断最终专注状态。"""
    if not detected_classes:
        return "neutral"

    states = set()
    for cls in detected_classes:
        state = CLASS_STATE_MAP.get(cls)
        if state:
            states.add(state)

    if not states:
        return "neutral"

    # 按优先级取最高
    for s in PRIORITY:
        if s in states:
            return s

    return "neutral"


def process_json_files(infer_dir: str) -> list[dict]:
    """读取推理目录下所有 JSON，逐图推断专注状态。"""
    json_files = sorted(glob.glob(str(Path(infer_dir) / "**" / "*.json"), recursive=True))

    # 排除 final_results.json 自身（避免重复处理）
    json_files = [f for f in json_files if Path(f).name != "final_results.json"]

    if not json_files:
        print(f"[警告] 在 '{infer_dir}' 下未找到任何 JSON 文件。")
        return []

    results = []
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)

        source = data.get("source", jf)
        detections = data.get("detections", [])
        detected_classes = [d["class_name"] for d in detections]
        state = infer_state(detected_classes)

        entry = {
            "source": source,
            "detected_classes": detected_classes,
            "final_state": state,
            "detections": detections,
        }
        results.append(entry)
        print(f"  {Path(source).name:30s}  类别: {detected_classes}  -> {state}")

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="专注状态规则推断脚本")
    parser.add_argument("--infer-dir", type=str, default="runs/infer/exp",
                        help="infer.py 输出的 JSON 目录")
    parser.add_argument("--output", type=str, default="final_results.json",
                        help="最终结果输出文件路径")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"正在读取推理结果目录: {args.infer_dir}")
    results = process_json_files(args.infer_dir)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n已处理 {len(results)} 张图片，最终结果保存至: {output_path}")

    # 统计汇总
    if results:
        from collections import Counter
        counter = Counter(r["final_state"] for r in results)
        print("\n状态分布:")
        for state in PRIORITY:
            print(f"  {state:12s}: {counter.get(state, 0)} 张")


if __name__ == "__main__":
    main()
