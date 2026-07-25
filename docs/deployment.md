# AIseeing 一键部署

docker-compose 三个服务:api(CSL-PMNet + Agent + Twin)、frontend(教师驾驶舱)、redis(视频处理队列预留)。

## 前置

1. 安装 Docker 与 Docker Compose
2. 确保 `runs/baseline_v2_1/best.pt` 存在(由 Phase 0 冻结,本地 `runs/` 目录)

## 启动

```bash
docker compose up --build -d
```

启动后:

| 服务 | 地址 | 用途 |
|---|---|---|
| 教师驾驶舱 | http://localhost:8080 | 前端 UI |
| API | http://localhost:8000 | FastAPI 推理接口 |
| Redis | localhost:6379 | 视频处理队列预留 |

健康检查:

```bash
curl http://localhost:8000/health
```

## 架构

```
浏览器 :8080
   │
   ▼
nginx (frontend 容器)
   │  /agent/* /health 反代
   ▼
FastAPI (api 容器)
   ├── /infer, /infer/batch    (旧规则 ProxyStateEngine)
   ├── /agent/analyze          (CSL-PMNet + Agent 链)
   ├── /agent/twin/{id}        (Student Digital Twin)
   └── /health, /rules
   │
   ▼
runs/baseline_v2_1/best.pt (只读挂载)
```

## checkpoint 挂载

`runs/` 目录以只读 volume 挂载到 api 容器 `/app/runs/`。fuse 脚本和 evaluate 通过相对路径 `runs/baseline_v2_1/best.pt` 访问。如需更换 checkpoint,修改宿主 `runs/` 内容后重启 api 容器。

## 视频处理流程(待接入 redis)

计划 Phase 6 目标:视频上传 → 自动分析 → 报告。当前 api + agent 链已就绪,redis 已起,后续可加:

1. 上传端点接收视频,写入队列
2. worker 拉取视频,跑 YOLO 检测 + ByteTrack + fuse + Agent
3. 报告落盘并通知前端

`pipeline/image_to_report.py` 已有单图报告生成逻辑可复用。

## 停止

```bash
docker compose down
```

## 仅跑 API(无前端)

```bash
docker compose up -d api
```

## CPU 推理延迟

CSL-PMNet 窗口级推理在 CPU 上单窗口约 5-15ms(视序列长度),适合实时课堂分析。YOLO 检测若需 GPU,单独拆 model-server 服务。
