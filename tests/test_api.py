"""测试：课堂行为识别 API

两阶段：行为识别（read/write/lookup/raise_hand/turn_head/stand/discuss/sleep/phone/head_down）
        状态推断（active_engaged/passive_engaged/suspected_distracted/suspected_fatigued）
"""
from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)


def test_health() -> None:
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}


def test_infer_suspected_distracted() -> None:
    """turn_head x3 + lookup => suspected_distracted"""
    payload = {
        'student_id': 12,
        'time_window': '00:02:10-00:02:30',
        'window_seconds': 20,
        'actions': [
            {'label': 'turn_head', 'duration': 1.2},
            {'label': 'turn_head', 'duration': 1.1},
            {'label': 'turn_head', 'duration': 1.0},
            {'label': 'lookup',    'duration': 3.0},
            {'label': 'write',     'duration': 2.0},
        ],
    }
    response = client.post('/infer', json=payload)
    body = response.json()
    assert response.status_code == 200
    assert body['student_id'] == 12
    assert body['state'] == 'suspected_distracted'
    assert body['confidence'] >= 0.55
    # 第一阶段字段存在
    assert 'detected_behaviors' in body
    assert 'behavior_durations' in body
    assert 'behavior_counts' in body
    assert 'turn_head' in body['detected_behaviors']


def test_infer_active_engaged() -> None:
    """read + write 主导 => active_engaged"""
    payload = {
        'student_id': 5,
        'time_window': '00:01:00-00:01:20',
        'window_seconds': 20,
        'actions': [
            {'label': 'read',  'duration': 8.0},
            {'label': 'write', 'duration': 6.0},
        ],
    }
    response = client.post('/infer', json=payload)
    body = response.json()
    assert response.status_code == 200
    assert body['state'] == 'active_engaged'


def test_infer_response_includes_stable_state_payload() -> None:
    payload = {
        'student_id': 3,
        'time_window': '00:00:00-00:00:20',
        'window_seconds': 20,
        'actions': [
            {'label': 'read', 'duration': 3.0},
            {'label': 'write', 'duration': 2.0},
        ],
    }

    response = client.post('/infer', json=payload)
    body = response.json()

    assert response.status_code == 200
    assert body['state']
    assert isinstance(body['confidence'], float)
    assert isinstance(body['evidence'], dict)
    assert 'state_scores' in body
    assert 'triggered_rules' in body


def test_infer_suspected_fatigued() -> None:
    """stand => suspected_fatigued"""
    payload = {
        'student_id': 7,
        'time_window': '00:03:00-00:03:20',
        'window_seconds': 20,
        'actions': [
            {'label': 'stand', 'duration': 4.0},
            {'label': 'stand', 'duration': 3.0},
        ],
    }
    response = client.post('/infer', json=payload)
    body = response.json()
    assert response.status_code == 200
    assert body['state'] == 'suspected_fatigued'


def test_infer_passive_engaged() -> None:
    """lookup 主导 => passive_engaged"""
    payload = {
        'student_id': 9,
        'time_window': '00:04:00-00:04:20',
        'window_seconds': 20,
        'actions': [
            {'label': 'lookup', 'duration': 9.0},
            {'label': 'read',   'duration': 1.0},
        ],
    }
    response = client.post('/infer', json=payload)
    body = response.json()
    assert response.status_code == 200
    assert body['state'] == 'passive_engaged'


def test_infer_batch() -> None:
    payload = {
        'records': [
            {
                'student_id': 12,
                'time_window': '00:02:10-00:02:30',
                'window_seconds': 20,
                'actions': [
                    {'label': 'turn_head', 'duration': 1.2},
                    {'label': 'turn_head', 'duration': 1.1},
                    {'label': 'turn_head', 'duration': 1.0},
                ],
            },
            {
                'student_id': 21,
                'time_window': '00:02:30-00:02:50',
                'window_seconds': 20,
                'actions': [
                    {'label': 'write', 'duration': 6.5},
                    {'label': 'read',  'duration': 3.0},
                ],
            },
        ]
    }
    response = client.post('/infer/batch', json=payload)
    body = response.json()
    assert response.status_code == 200
    assert body['total'] == 2
    assert len(body['records']) == 2
    states = [r['state'] for r in body['records']]
    assert states[0] == 'suspected_distracted'
    assert states[1] == 'active_engaged'


def test_aggregate_timeline() -> None:
    payload = {
        'results': [
            {'student_id': 12, 'time_window': '00:00:00-00:00:20',
             'window_seconds': 20, 'state': 'active_engaged',    'confidence': 0.88},
            {'student_id': 12, 'time_window': '00:00:20-00:00:40',
             'window_seconds': 20, 'state': 'suspected_distracted', 'confidence': 0.74},
            {'student_id': 12, 'time_window': '00:00:40-00:01:00',
             'window_seconds': 20, 'state': 'suspected_distracted', 'confidence': 0.76},
        ]
    }
    response = client.post('/aggregate/timeline', json=payload)
    body = response.json()
    assert response.status_code == 200
    assert body['student_id'] == 12
    assert body['total_windows'] == 3
    assert body['state_distribution']['suspected_distracted'] == 0.6667
    assert body['duration_by_state']['suspected_distracted'] == 40.0
    assert isinstance(body['risk_hints'], list)
    assert len(body['risk_hints']) >= 1


def test_aggregate_timeline_invalid_student_mix() -> None:
    payload = {
        'results': [
            {'student_id': 12, 'time_window': '00:00:00-00:00:20',
             'window_seconds': 20, 'state': 'active_engaged',    'confidence': 0.88},
            {'student_id': 13, 'time_window': '00:00:20-00:00:40',
             'window_seconds': 20, 'state': 'suspected_distracted', 'confidence': 0.72},
        ]
    }
    response = client.post('/aggregate/timeline', json=payload)
    body = response.json()
    assert response.status_code == 422
    assert body['message'] == '请求参数校验失败'
    assert any('同一个 student_id' in err['message'] for err in body['errors'])


def test_get_rules() -> None:
    response = client.get('/rules')
    body = response.json()
    assert response.status_code == 200
    assert set(body['states']) == {'active_engaged', 'passive_engaged', 'suspected_distracted', 'suspected_fatigued'}
    assert 'behavior_to_state' in body
    bts = body['behavior_to_state']
    assert bts['read']       == 'active_engaged'
    assert bts['write']      == 'active_engaged'
    assert bts['raise_hand'] == 'active_engaged'
    assert bts['discuss']    == 'active_engaged'
    assert bts['lookup']     == 'passive_engaged'
    assert bts['turn_head']  == 'suspected_distracted'
    assert bts['phone']      == 'suspected_distracted'
    assert bts['stand']      == 'suspected_fatigued'
    assert bts['sleep']      == 'suspected_fatigued'
    assert bts['head_down']  == 'suspected_fatigued'
