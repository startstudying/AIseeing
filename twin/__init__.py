"""AIseeing Student Digital Twin

用 CSL-PMNet 在多个时间窗上的输出聚合出单个学生的数字画像,
纯后处理,不引入新推理。供前端展示与教学反馈引用。
"""
from twin.student_profile import (
    StudentDigitalTwin,
    build_student_profile,
    build_profiles,
)

__all__ = [
    "StudentDigitalTwin",
    "build_student_profile",
    "build_profiles",
]
