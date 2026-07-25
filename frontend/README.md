# AIseeing 教师驾驶舱前端

Vite + React + TypeScript + ECharts + Tailwind 的单页驾驶舱,展示 CSL-PMNet + Agent 链的可解释课堂分析结果。

## 启动

```bash
# 1. 启动后端 API(默认 8000 端口)
cd .. && python -m uvicorn api.app:app --host 127.0.0.1 --port 8000

# 2. 启动前端
cd frontend
npm install
npm run dev
```

打开 http://127.0.0.1:5173

若后端不在 8000,用环境变量指定:

```bash
AISEEING_API_TARGET=http://127.0.0.1:8001 npm run dev
```

## 功能

- **课堂注意力曲线**:各时间窗的主动参与 / 分心 / 疲劳占比
- **全程状态分布**:CSL-PMNet 四状态的环形图
- **AI 教学建议**:每条建议带 `rationale`,引用 evidence(占比、高频行为)
- **可解释,不评分**:只展示"为什么认为参与下降",不展示学生分数

## 数据来源

点击"开始分析"用内置演示数据(`public/agent_fuse_input.json`)调 `/agent/analyze`;也可上传 `fuse_yolo_csl_pmnet.py` 产出的 fuse JSON。

## 构建

```bash
npm run build   # 产出 dist/,可由 FastAPI 静态托管或 nginx 部署
```
