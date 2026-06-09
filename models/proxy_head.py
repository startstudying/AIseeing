"""行为识别代理状态头

第一阶段：行为标签集（统一标签体系）
  read, write, lookup, raise_hand, turn_head, stand, discuss, sleep, phone, head_down

第二阶段：状态推断规则（统一标签体系）
  active_engaged      <- read / write / raise_hand / discuss
  passive_engaged     <- lookup
  suspected_distracted <- turn_head / phone
  suspected_fatigued  <- sleep / head_down / stand

兼容旧标签映射：
  focused    -> active_engaged
  neutral    -> passive_engaged
  distracted -> suspected_distracted
  warning    -> suspected_fatigued
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

# 合法行为标签（统一标签体系）
# 包含训练模型输出的 7 类标签 + 兼容旧标签
VALID_BEHAVIORS = frozenset({
    'read', 'write', 'lookup', 'raise_hand', 'turn_head', 'stand', 'discuss',
    'sleep', 'phone', 'head_down', 'unknown',
    'drinking', 'lecture', 'play_phone', 'sleeping', 'talking', 'watch_computer', 'writing',
})

# 行为 -> 状态 快速映射（规则降级用）
# 使用新的统一状态标签
BEHAVIOR_STATE_MAP = {
    'read':       'active_engaged',
    'write':      'active_engaged',
    'raise_hand': 'active_engaged',
    'discuss':    'active_engaged',
    'lecture':    'active_engaged',
    'talking':    'active_engaged',
    'writing':    'active_engaged',
    'lookup':     'passive_engaged',
    'watch_computer': 'passive_engaged',
    'drinking':   'passive_engaged',
    'turn_head':  'suspected_distracted',
    'phone':      'suspected_distracted',
    'play_phone': 'suspected_distracted',
    'sleep':      'suspected_fatigued',
    'head_down':  'suspected_fatigued',
    'stand':      'suspected_fatigued',
    'sleeping':   'suspected_fatigued',
}


@dataclass(frozen=True)
class BehaviorDecision:
    """行为识别 + 状态推断结果"""
    # ---- 第一阶段：行为识别 ----
    detected_behaviors: list[str]         # 本窗口出现的行为标签列表
    behavior_durations: dict[str, float]  # 每种行为的累计时长(s)
    behavior_counts: dict[str, int]       # 每种行为的出现次数

    # ---- 第二阶段：状态推断 ----
    state: str                            # active_engaged / passive_engaged / suspected_distracted / suspected_fatigued
    confidence: float
    state_scores: dict[str, float]
    normalized_features: dict[str, float]
    triggered_rules: dict[str, list[str]]
    blocked_rules: dict[str, list[str]]
    reasons: list[str]

    # ---- 原始证据 ----
    evidence: dict[str, float | int]


class ProxyStateEngine:
    """行为识别 + 规则式状态推断引擎"""

    # Schema 校验规则
    REQUIRED_STATE_FIELDS = {'positive_features', 'negative_features', 'min_score', 'hard_triggers', 'hard_blocks'}

    def __init__(self, rules_path: str | Path):
        self.rules_path = Path(rules_path)
        with self.rules_path.open('r', encoding='utf-8') as f:
            self.rules = yaml.safe_load(f)
        self._validate_rules()

    def _validate_rules(self) -> None:
        """校验规则文件格式"""
        if 'states' not in self.rules:
            raise ValueError("Rules file must contain 'states' section")
        
        states = self.rules['states']
        if not states:
            raise ValueError("No states defined in rules")
        
        for state_name, state_rule in states.items():
            missing = self.REQUIRED_STATE_FIELDS - set(state_rule.keys())
            if missing:
                raise ValueError(f"State '{state_name}' missing required fields: {missing}")
            
            # 校验数值类型
            if not isinstance(state_rule.get('min_score'), (int, float)):
                raise ValueError(f"State '{state_name}': min_score must be a number")
            
            # 校验 hard_triggers 和 hard_blocks 格式
            for cond_list_name in ['hard_triggers', 'hard_blocks']:
                cond_list = state_rule.get(cond_list_name, [])
                if not isinstance(cond_list, list):
                    raise ValueError(f"State '{state_name}': {cond_list_name} must be a list")
                for i, cond in enumerate(cond_list):
                    if not isinstance(cond, dict) or 'feature' not in cond:
                        raise ValueError(f"State '{state_name}': {cond_list_name}[{i}] must have 'feature' key")
                    if not any(k in cond for k in ['gte', 'lte', 'eq']):
                        raise ValueError(f"State '{state_name}': {cond_list_name}[{i}] must have one of gte/lte/eq")
        
        print(f"[ProxyStateEngine] Rules validated: {len(states)} states loaded")

    def infer(self, actions: Iterable[dict], window_seconds: float) -> BehaviorDecision:
        """推断单个时间窗的课堂行为状态。

        Args:
            actions: 行为事件列表，每项含 label(str) 和 duration(float, 秒)
            window_seconds: 时间窗长度（秒）

        Returns:
            BehaviorDecision — 包含行为识别结果与推断状态
        """
        action_list = list(actions)
        safe_window = max(float(window_seconds), 1e-6)
        durations: Counter[str] = Counter()
        counts: Counter[str] = Counter()

        for action in action_list:
            label = action['label']
            # 处理未知标签
            if label not in VALID_BEHAVIORS:
                label = 'unknown'
            duration = float(action.get('duration', 0.0))
            durations[label] += duration
            counts[label] += 1

        # ---- 第一阶段：行为识别汇总 ----
        detected_behaviors = sorted(set(
            a['label'] for a in action_list if a['label'] in VALID_BEHAVIORS
        ))
        behavior_durations = {k: round(v, 3) for k, v in durations.items()}
        behavior_counts = dict(counts)

        # ---- 特征工程 ----
        features: dict[str, float | int] = {
            'window_seconds':   float(window_seconds),
            'action_switches':  max(len(action_list) - 1, 0),
            'turn_head_count':  counts['turn_head'],
            'stand_count':      counts['stand'],
            'raise_hand_count': counts['raise_hand'],
            'sleep_count':      counts['sleep'],
            'phone_count':      counts['phone'],
            'head_down_count':  counts['head_down'],
            'read_duration':    durations['read'],
            'write_duration':   durations['write'],
            'lookup_duration':  durations['lookup'],
            'discuss_duration': durations['discuss'],
            'stand_duration':   durations['stand'],
            'sleep_duration':   durations['sleep'],
            'phone_duration':   durations['phone'],
            'head_down_duration': durations['head_down'],
            # 训练模型新增行为
            'drinking_count':     counts['drinking'],
            'drinking_duration':  durations['drinking'],
            'lecture_count':      counts['lecture'],
            'lecture_duration':   durations['lecture'],
            'play_phone_count':   counts['play_phone'],
            'play_phone_duration': durations['play_phone'],
            'sleeping_count':     counts['sleeping'],
            'sleeping_duration':  durations['sleeping'],
            'talking_count':      counts['talking'],
            'talking_duration':   durations['talking'],
            'watch_computer_count': counts['watch_computer'],
            'watch_computer_duration': durations['watch_computer'],
            'writing_count':      counts['writing'],
            'writing_duration':   durations['writing'],
        }

        normalized_features: dict[str, float] = {
            'read_ratio':    self._clamp(durations['read']    / safe_window),
            'write_ratio':   self._clamp(durations['write']   / safe_window),
            'lookup_ratio':  self._clamp(durations['lookup']  / safe_window),
            'discuss_ratio': self._clamp(durations['discuss'] / safe_window),
            'stand_ratio':   self._clamp(durations['stand']   / safe_window),
            'sleep_ratio':   self._clamp(durations['sleep']   / safe_window),
            'phone_ratio':   self._clamp(durations['phone']   / safe_window),
            'head_down_ratio': self._clamp(durations['head_down'] / safe_window),
            # 训练模型新增行为
            'drinking_ratio':    self._clamp(durations['drinking']    / safe_window),
            'lecture_ratio':     self._clamp(durations['lecture']     / safe_window),
            'play_phone_ratio':  self._clamp(durations['play_phone']  / safe_window),
            'sleeping_ratio':    self._clamp(durations['sleeping']    / safe_window),
            'talking_ratio':     self._clamp(durations['talking']     / safe_window),
            'watch_computer_ratio': self._clamp(durations['watch_computer'] / safe_window),
            'writing_ratio':     self._clamp(durations['writing']     / safe_window),
        }
        all_features: dict[str, float | int] = {**features, **normalized_features}

        # ---- 第二阶段：状态推断评分 ----
        states = self.rules['states']
        state_scores: dict[str, float] = {}
        triggered_rules: dict[str, list[str]] = {}
        blocked_rules: dict[str, list[str]] = {}
        qualified: dict[str, bool] = {}

        for state_name, state_rule in states.items():
            score, triggered, blocked, is_qualified = self._score_state(state_rule, all_features)
            state_scores[state_name] = round(score, 4)
            triggered_rules[state_name] = triggered
            blocked_rules[state_name] = blocked
            qualified[state_name] = is_qualified

        # 选出得分最高且合格的状态
        ranked = sorted(state_scores.items(), key=lambda item: item[1], reverse=True)
        selected_state: str | None = None
        for state_name, _ in ranked:
            if qualified[state_name]:
                selected_state = state_name
                break

        reasons: list[str]
        if selected_state is None:
            selected_state = self._fallback_state(durations, safe_window)
            reasons = [
                f'fallback to {selected_state}: no state passed scoring rules',
                'used dominant behavior ratio as fallback heuristic',
            ]
        else:
            reasons = [
                f'selected {selected_state} (score={state_scores[selected_state]:.3f})',
            ]
            if triggered_rules[selected_state]:
                reasons.append('key evidence: ' + '; '.join(triggered_rules[selected_state][:3]))

        conflict_notes = self._build_conflict_notes(
            selected_state, normalized_features, features, state_scores, qualified
        )
        reasons.extend(conflict_notes)

        confidence = self._compute_confidence(state_scores, qualified)

        return BehaviorDecision(
            detected_behaviors=detected_behaviors,
            behavior_durations=behavior_durations,
            behavior_counts=behavior_counts,
            state=selected_state,
            confidence=confidence,
            state_scores=state_scores,
            normalized_features=normalized_features,
            triggered_rules=triggered_rules,
            blocked_rules=blocked_rules,
            reasons=reasons,
            evidence=features,
        )

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _score_state(
        self,
        state_rule: dict,
        features: dict[str, float | int],
    ) -> tuple[float, list[str], list[str], bool]:
        score = 0.0
        triggered: list[str] = []

        for fname, weight in state_rule.get('positive_features', {}).items():
            value = float(features.get(fname, 0.0))
            if value > 0:
                contrib = float(weight) * value
                score += contrib
                triggered.append(f'+{fname}*{weight}=>{contrib:.3f}')

        for fname, weight in state_rule.get('negative_features', {}).items():
            value = float(features.get(fname, 0.0))
            if value > 0:
                penalty = float(weight) * value
                score -= penalty
                triggered.append(f'-{fname}*{weight}=>{penalty:.3f}')

        blocked: list[str] = []
        for cond in state_rule.get('hard_blocks', []):
            if self._cond_hit(cond, features):
                blocked.append(self._fmt_cond('hard_block', cond))

        ht_hits: list[str] = []
        for cond in state_rule.get('hard_triggers', []):
            if self._cond_hit(cond, features):
                hit = self._fmt_cond('hard_trigger', cond)
                ht_hits.append(hit)
                triggered.append(hit)
                score += 0.15

        min_score = float(state_rule.get('min_score', 0.0))
        is_qualified = (not blocked) and (score >= min_score or bool(ht_hits))
        return score, triggered, blocked, is_qualified

    def _cond_hit(self, cond: dict, features: dict[str, float | int]) -> bool:
        value = float(features.get(cond.get('feature', ''), 0.0))
        if 'gte' in cond:
            return value >= float(cond['gte'])
        if 'lte' in cond:
            return value <= float(cond['lte'])
        if 'eq' in cond:
            return value == float(cond['eq'])
        return False

    def _fmt_cond(self, prefix: str, cond: dict) -> str:
        fname = cond.get('feature', '?')
        if 'gte' in cond:
            return f'{prefix} {fname}>={cond["gte"]}'
        if 'lte' in cond:
            return f'{prefix} {fname}<={cond["lte"]}'
        if 'eq' in cond:
            return f'{prefix} {fname}=={cond["eq"]}'
        return f'{prefix} {fname}'

    def _fallback_state(self, durations: Counter, window: float) -> str:
        """当评分规则全部失败时，按主导行为推断状态。"""
        if not durations:
            return 'passive_engaged'
        dominant = max(durations, key=lambda k: durations[k])
        return BEHAVIOR_STATE_MAP.get(dominant, 'passive_engaged')

    def _build_conflict_notes(
        self,
        selected_state: str,
        norm: dict[str, float],
        features: dict[str, float | int],
        state_scores: dict[str, float],
        qualified: dict[str, bool],
    ) -> list[str]:
        notes: list[str] = []

        active_high = (norm.get('read_ratio', 0) + norm.get('write_ratio', 0) + norm.get('lecture_ratio', 0) + norm.get('writing_ratio', 0)) >= 0.40
        distracted_high = int(features.get('turn_head_count', 0)) >= 3
        fatigued_present = int(features.get('stand_count', 0)) >= 1 or int(features.get('sleep_count', 0)) >= 1 or int(features.get('sleeping_count', 0)) >= 1
        phone_present = int(features.get('phone_count', 0)) >= 1 or int(features.get('play_phone_count', 0)) >= 1

        if active_high and distracted_high:
            notes.append(
                'conflict: active_engaged behavior (read/write/lecture/writing) high but turn_head_count>=3 detected'
            )
        if fatigued_present and selected_state == 'active_engaged':
            notes.append(
                'conflict: stand/sleep/sleeping detected but state resolved to active_engaged — verify detection accuracy'
            )
        if phone_present and selected_state == 'active_engaged':
            notes.append(
                'conflict: phone/play_phone detected but state resolved to active_engaged — verify detection accuracy'
            )

        sorted_scores = sorted(state_scores.items(), key=lambda x: x[1], reverse=True)
        if len(sorted_scores) >= 2:
            top, top_s = sorted_scores[0]
            sec, sec_s = sorted_scores[1]
            if qualified.get(sec, False) and (top_s - sec_s) < 0.20:
                notes.append(
                    f'close competition: {top}({top_s:.3f}) vs {sec}({sec_s:.3f})'
                )

        return notes

    def _compute_confidence(
        self,
        state_scores: dict[str, float],
        qualified: dict[str, bool],
    ) -> float:
        eligible = [s for state, s in state_scores.items() if qualified.get(state)]
        if not eligible:
            return 0.35
        ranked = sorted(eligible, reverse=True)
        best = ranked[0]
        second = ranked[1] if len(ranked) > 1 else 0.0
        margin = max(best - second, 0.0)
        confidence = 0.55 + min(margin / 1.5, 0.40)
        return round(min(max(confidence, 0.0), 0.99), 3)

    def _clamp(self, value: float) -> float:
        return round(min(max(value, 0.0), 1.0), 4)
