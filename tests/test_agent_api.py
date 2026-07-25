"""Agent / Twin API 路由测试"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_agent_analyze_returns_classroom_report() -> None:
    fuse = json.loads((EXAMPLES / "agent_fuse_input.json").read_text(encoding="utf-8"))
    response = client.post("/agent/analyze", json={"windows": fuse["windows"]})

    assert response.status_code == 200
    body = response.json()
    # 样例 10 个 window 跨 2 个时间窗、5 名学生
    assert body["total_windows"] == 2
    assert body["total_students"] == 5
    assert "overall_state_distribution" in body
    assert isinstance(body["attention_curve"], list)
    assert len(body["attention_curve"]) >= 1
    # 样例第二窗有分心/疲劳/下降,应产生需关注学生
    assert isinstance(body["at_risk_students"], list)
    assert isinstance(body["summary"], str)
    # 每条建议带可解释 rationale
    for sug in body["top_suggestions"]:
        assert "suggestions" in sug
        assert "rationale" in sug
        assert sug["rationale"]  # 非空


def test_agent_twin_returns_student_profile() -> None:
    fuse = json.loads((EXAMPLES / "agent_fuse_input.json").read_text(encoding="utf-8"))
    response = client.post("/agent/twin/2", json={"windows": fuse["windows"]})

    assert response.status_code == 200
    body = response.json()
    assert body["student_id"] == 2
    assert body["total_windows"] == 2  # 2 个时间窗
    assert body["participation_level"] in {"high", "medium", "low", "at_risk"}
    assert isinstance(body["attention_pattern"], dict)
    assert isinstance(body["fatigue_curve"], list)
    assert len(body["fatigue_curve"]) == 2


def test_agent_twin_404_for_unknown_student() -> None:
    fuse = json.loads((EXAMPLES / "agent_fuse_input.json").read_text(encoding="utf-8"))
    response = client.post("/agent/twin/999", json={"windows": fuse["windows"]})

    assert response.status_code == 404


def test_agent_analyze_rejects_empty_windows() -> None:
    response = client.post("/agent/analyze", json={"windows": []})
    assert response.status_code == 422
