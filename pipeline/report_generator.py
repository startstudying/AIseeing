"""可解释报告生成器

将 ProxyStateEngine 的推断结果转换为人类可读的结构化报告，
并支持时间轴多窗聚合摘要。
"""
from __future__ import annotations

from typing import Iterable

from models.proxy_head import BehaviorDecision


# 行为标签 -> 中文（使用统一标签体系，含训练模型新增的7类）
BEHAVIOR_CN = {
    'read': '阅读',
    'write': '书写',
    'lookup': '抬头看',
    'raise_hand': '举手',
    'turn_head': '扭头',
    'stand': '站立',
    'discuss': '讨论',
    'sleep': '睡觉',
    'phone': '玩手机',
    'head_down': '低头',
    'unknown': '未知',
    'drinking': '喝水',
    'lecture': '听讲',
    'play_phone': '玩手机',
    'sleeping': '睡觉',
    'talking': '交谈',
    'watch_computer': '看电脑',
    'writing': '书写',
}

# 状态标签 -> 中文（使用统一标签体系）
STATE_CN = {
    'active_engaged': '高参与',
    'passive_engaged': '正常参与',
    'suspected_distracted': '疑似分心',
    'suspected_fatigued': '疑似困倦',
    # 兼容旧标签
    'focused': '高参与',
    'neutral': '正常参与',
    'distracted': '疑似分心',
    'warning': '疑似异常',
}


class ReportGenerator:
    """生成可解释的课堂行为分析报告。"""

    def generate(
        self,
        decision: BehaviorDecision,
        student_id: int,
        time_window: str,
        window_seconds: float,
    ) -> dict:
        """为单个时间窗生成报告。"""
        detected_behaviors = []
        for label in decision.detected_behaviors:
            detected_behaviors.append({
                'label': label,
                'label_cn': BEHAVIOR_CN.get(label, label),
                'duration_sec': decision.behavior_durations.get(label, 0.0),
                'count': decision.behavior_counts.get(label, 0),
            })

        state_cn = STATE_CN.get(decision.state, decision.state)

        # 构建证据链文本
        evidence_parts = []
        if detected_behaviors:
            main = detected_behaviors[0]
            evidence_parts.append(
                f"主要行为为{main['label_cn']}（持续{main['duration_sec']}秒）"
            )
        if decision.reasons:
            # 取第一条非冲突、非 fallback 的关键证据
            key_reasons = [
                r for r in decision.reasons
                if not r.startswith('conflict') and 'fallback' not in r
            ]
            if key_reasons:
                evidence_parts.append(f"关键证据：{key_reasons[0]}")
            else:
                evidence_parts.append(f"关键证据：{decision.reasons[0]}")

        evidence = '；'.join(evidence_parts)
        if not evidence:
            evidence = '未检测到有效行为。'

        risk_hints = self._risk_hints(
            decision.state,
            decision.confidence,
            decision.normalized_features,
            decision.behavior_counts,
        )

        return {
            'student_id': student_id,
            'time_window': time_window,
            'window_seconds': window_seconds,
            'state': decision.state,
            'state_cn': state_cn,
            'confidence': decision.confidence,
            'behavior_summary': {
                'detected_behaviors': detected_behaviors,
            },
            'evidence': evidence,
            'risk_hints': risk_hints,
            'state_scores': decision.state_scores,
            'normalized_features': decision.normalized_features,
            'triggered_rules': decision.triggered_rules,
        }

    def generate_timeline_summary(
        self,
        reports: Iterable[dict],
        student_id: int | None = None,
    ) -> dict:
        """聚合多个时间窗报告，生成时间轴摘要。"""
        reports = list(reports)
        if not reports:
            return {
                'student_id': student_id,
                'total_windows': 0,
                'state_distribution': {},
                'average_confidence': 0.0,
                'duration_by_state': {},
                'risk_hints': ['无数据。'],
            }

        sid = student_id or reports[0]['student_id']
        total = len(reports)

        counts: dict[str, int] = {}
        duration_by_state: dict[str, float] = {}
        conf_sum = 0.0

        for r in reports:
            st = r['state']
            counts[st] = counts.get(st, 0) + 1
            duration_by_state[st] = duration_by_state.get(st, 0.0) + r.get('window_seconds', 20.0)
            conf_sum += r['confidence']

        state_distribution = {
            s: round(c / total, 4) for s, c in sorted(counts.items())
        }
        average_confidence = round(conf_sum / total, 4)

        risk_hints: list[str] = []
        # 使用新的统一状态标签
        distracted_ratio = state_distribution.get('suspected_distracted', 0.0) or state_distribution.get('distracted', 0.0)
        warning_ratio = state_distribution.get('suspected_fatigued', 0.0) or state_distribution.get('warning', 0.0)
        focused_ratio = state_distribution.get('active_engaged', 0.0) or state_distribution.get('focused', 0.0)

        if distracted_ratio >= 0.4:
            risk_hints.append('疑似分心占比高，建议关注学生注意力。')
        if warning_ratio >= 0.2:
            risk_hints.append('出现异常行为（站立/离座），建议及时干预。')
        if focused_ratio < 0.3 and average_confidence >= 0.6:
            risk_hints.append('专注占比偏低，课堂参与度不足。')
        if average_confidence < 0.60:
            risk_hints.append('整体置信度偏低，建议补充更稳定的行为识别输入。')
        if not risk_hints:
            risk_hints.append('状态整体稳定，未发现显著风险。')

        return {
            'student_id': sid,
            'total_windows': total,
            'state_distribution': state_distribution,
            'average_confidence': average_confidence,
            'duration_by_state': {k: round(v, 3) for k, v in sorted(duration_by_state.items())},
            'risk_hints': risk_hints,
        }

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _risk_hints(
        self,
        state: str,
        confidence: float,
        normalized_features: dict[str, float],
        behavior_counts: dict[str, int],
    ) -> list[str]:
        hints: list[str] = []
        # 使用新的统一状态标签
        if state == 'active_engaged':
            hints.append('学生参与度高，学习状态良好。')
        elif state == 'passive_engaged':
            hints.append('学生处于正常听课状态，可适当引导互动。')
        elif state == 'suspected_distracted':
            hints.append('学生注意力分散，建议关注或提醒。')
        elif state == 'suspected_fatigued':
            hints.append('学生出现疲劳或困倦迹象，建议及时关注。')
        # 兼容旧标签
        elif state == 'focused':
            hints.append('学生参与度高，学习状态良好。')
        elif state == 'neutral':
            hints.append('学生处于正常听课状态，可适当引导互动。')
        elif state == 'distracted':
            hints.append('学生注意力分散，建议关注或提醒。')
        elif state == 'warning':
            hints.append('学生出现站立或离座行为，建议及时关注。')

        turn_head = behavior_counts.get('turn_head', 0)
        phone_ratio = normalized_features.get('phone_ratio', 0.0)
        play_phone_ratio = normalized_features.get('play_phone_ratio', 0.0)
        sleeping_ratio = normalized_features.get('sleeping_ratio', 0.0)
        if turn_head >= 3 and state not in ('suspected_distracted', 'distracted'):
            hints.append('检测到多次扭头行为，但状态未判定为分心，建议复核。')
        if phone_ratio >= 0.15 or play_phone_ratio >= 0.15:
            hints.append('检测到使用手机迹象，建议关注。')
        if sleeping_ratio >= 0.10:
            hints.append('检测到睡觉/趴桌迹象，建议关注。')
        if confidence < 0.60:
            hints.append('状态推断置信度偏低，建议结合现场观察确认。')

        return hints
