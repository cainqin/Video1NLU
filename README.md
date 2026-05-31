# Video1NLU - 视频内容智能分析与关键信息提取系统

基于本地 AI 模型的视频内容智能分析平台，集成语音识别、目标检测、场景理解与智能摘要等多项功能，提供 Web 操作界面与 RESTful API。

---

## 目录

- [功能特性](#功能特性)
- [架构说明](#架构说明)
- [技术栈](#技术栈)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [配置文件说明](#配置文件说明)
- [使用指南](#使用指南)
- [API 接口](#api-接口)
- [注意事项](#注意事项)
- [常见问题](#常见问题)

---

## 功能特性

### 核心功能

| 功能模块 | 说明 | 模型 |
|---------|------|------|
| 语音转文字 | 从视频中提取音频并转换为文字，支持多语言自动识别 | faster-whisper (base) |
| 关键帧提取 | 基于场景切换检测自动提取视频代表性画面 | 帧差法 + 等间隔降级策略 |
| 目标检测 | 实时检测视频画面中 80 类常见物体（人物、车辆、动物等） | YOLOv8 nano |
| 场景理解 | 对关键帧进行场景分类和语义描述（24 种预定义场景） | CLIP ViT-B/32 (零样本) |
| 智能摘要 | 融合语音文字、场景描述和目标检测结果生成结构化视频摘要 | Ollama / OpenAI |

### 特色功能

- **实时视频预览** — MJPEG 流实时推流，带中文标注框和检测信息 HUD
- **Web 操作界面** — 浏览器上传视频，可视化查看分析结果
- **进度实时显示** — 分阶段进度条，每步都有详细状态提示
- **中文全界面** — Web 页面、标注标签、HUD 信息全部中文显示
- **GPU 加速** — 自动检测 NVIDIA GPU，关键模块运行在 CUDA 上
- **本地优先** — 全部 AI 模型本地运行，无需联网（Ollama 可选）

---

## 架构说明

```
┌─────────────────────────────────────────────────────────┐
│                    Web 前端 (浏览器)                      │
│   index.html + style.css + app.js                      │
│   └─ MJPEG 实时预览 / RESTful API 调用                  │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTP / WebSocket
┌──────────────────────▼──────────────────────────────────┐
│                FastAPI 后端服务                          │
│  ┌────────────────────────────────────────────────────┐ │
│  │  API 路由层 (routes.py)                            │ │
│  │  /api/v1/analyze → 上传+分析                       │ │
│  │  /api/v1/analyze/{id} → 查询结果                    │ │
│  │  /api/v1/analyze/{id}/preview → MJPEG 实时流        │ │
│  └──────────────┬─────────────────────────────────────┘ │
│                 │                                        │
│  ┌──────────────▼─────────────────────────────────────┐ │
│  │  分析管线 (analysis_pipeline.py)                    │ │
│  │  后台线程编排分析流程，进度上报                      │ │
│  └──┬───┬───┬───┬───┬───┬────────────────────────────┘ │
│     │   │   │   │   │   │                               │
│  ┌──▼──▼──▼──▼──▼──▼────────────────────────────────┐ │
│  │  模块层 (modules/)                                │ │
│  │                                                    │ │
│  │  video_processor    → 视频解码/音频提取/帧读取     │ │
│  │  speech_recognizer  → faster-whisper 语音识别      │ │
│  │  keyframe_extractor → 场景切换检测+关键帧提取      │ │
│  │  object_detector    → YOLOv8 目标检测+中文标注     │ │
│  │  visual_analyzer    → CLIP 场景分类与描述          │ │
│  │  summarizer         → LLM 摘要生成+规则降级       │ │
│  └────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

---

## 技术栈

### 后端

| 技术 | 用途 | 版本 |
|------|------|------|
| Python | 开发语言 | 3.11 |
| FastAPI | Web 框架，异步 API | 0.115+ |
| Uvicorn | ASGI 服务器（含热重载） | 0.32+ |
| Pydantic v2 | 数据模型验证 | 2.8+ |
| pydantic-settings | .env 配置管理 | 2.14+ |

### AI 模型

| 模型 | 用途 | 加载方式 |
|------|------|---------|
| faster-whisper (base) | 语音转文字 | CTranslate2 GPU 加速 |
| YOLOv8 nano | 目标检测 | Ultralytics，自动 GPU |
| CLIP ViT-B/32 | 场景理解 | HuggingFace Transformers |
| Ollama (llama3.2) | 内容摘要 | 本地 HTTP API |

### 音视频处理

| 库 | 用途 |
|----|------|
| OpenCV | 视频帧读取、缩放、图像处理、MJPEG 编码 |
| MoviePy | 音频提取（从视频中分离音轨） |

### 前端

| 技术 | 用途 |
|------|------|
| HTML5 | 页面结构 |
| CSS3 | 样式布局（flexbox/grid） |
| Vanilla JS | 交互逻辑（无框架依赖） |
| MJPEG over HTTP | 实时视频流推送 |

### GPU 加速层

```
CUDA 12.1 ← cuBLAS 11 ← cuDNN 9 (PyTorch) + cuDNN 8 (CTranslate2)
                          ↓
              NVIDIA GeForce RTX 4060 Laptop GPU
```

---

## 环境要求

### 硬件要求

| 组件 | 最低配置 | 推荐配置 |
|------|---------|---------|
| CPU | 4 核 2.0GHz | 8 核 3.0GHz+ |
| 内存 | 8GB | 16GB+ |
| GPU | NVIDIA GPU 6GB+ (可选) | RTX 3060+ 8GB |
| 硬盘 | 10GB 可用空间 | 20GB+ (SSD) |
| 网络 | 无需联网（首次需下载模型） | 宽带连接 |

### 软件要求

- **操作系统**: Windows 10/11 64bit
- **Python**: 3.9 - 3.11（推荐 3.11）
- **NVIDIA 驱动**: 535+（CUDA 12+ 支持）
- **Ollama**（可选，仅摘要功能需要）: 从 https://ollama.com 下载

### 依赖的 Python 包

| 包名 | 说明 |
|------|------|
| fastapi, uvicorn[standard] | Web 框架及服务器 |
| pytorch (2.4.1+cu118) | 深度学习框架（CUDA 版） |
| torchvision | 图像处理 |
| faster-whisper | 语音识别（CTranslate2 加速） |
| ultralytics | YOLOv8 目标检测 |
| transformers | CLIP 场景分类 |
| opencv-python-headless | 图像/视频处理 |
| moviepy | 音频提取 |
| Pillow | 中文文字渲染 |
| pydantic-settings | .env 配置 |
| httpx | HTTP 客户端（Ollama/OpenAI 调用） |

---

## 快速开始

### 1. 克隆项目

```bash
git clone <项目地址>
cd Video1NLU
```

### 2. 创建虚拟环境（可选）

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1    # Windows
```

### 3. 安装依赖

```bash
pip install torch==2.4.1+cu118 torchvision==0.19.1+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install fastapi uvicorn[standard] opencv-python-headless moviepy faster-whisper ultralytics transformers pydantic-settings httpx Pillow
pip install setuptools==68.2.2
pip install ctranslate2==3.24.0
```

### 4. 配置环境变量

复制 `.env.example` 为 `.env`，按需修改：

```bash
cp .env.example .env
```

默认配置即可直接运行（使用 Ollama + CUDA 自动检测）。

### 5. 下载 AI 模型（首次）

首次运行时会自动下载模型文件，约需 500MB - 1GB 空间。

| 模型 | 存储位置 | 大小 |
|------|---------|------|
| faster-whisper base | ~/.cache/huggingface/hub/ | ~500MB |
| YOLOv8 nano | ~/.cache/ultralytics/ | ~6MB |
| CLIP ViT-B/32 | ~/.cache/huggingface/hub/ | ~600MB |

> 如果网络受限，可先在其他机器下载后拷贝到缓存目录。

### 6. 启动服务

```bash
python run.py
```

启动后终端会显示：

```
============================================================
  Video1NLU - Video Content Intelligent Analysis
  Video 内容智能分析与关键信息提取系统
============================================================

  服务地址: http://0.0.0.0:8000
  API文档:  http://0.0.0.0:8000/docs
  当前LLM:  ollama (llama3.2)
  运行设备: CUDA (NVIDIA GeForce RTX 4060 Laptop GPU)

  上传目录: ./uploads
  输出目录: ./output

============================================================
```

### 7. 访问界面

浏览器打开 **http://localhost:8000** 即可使用。

---

## 配置文件说明

### .env 文件

所有配置通过 `.env` 文件管理，位于项目根目录：

```ini
# ---------- LLM 配置 ----------
LLM_PROVIDER=ollama              # ollama / openai
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2

# ---------- 服务器 ----------
HOST=0.0.0.0
PORT=8000

# ---------- AI 模型 ----------
WHISPER_MODEL=base               # tiny/base/small/medium/large
YOLO_MODEL=yolov8n.pt            # n/s/m/l/x
DEVICE=auto                      # auto / cpu / cuda

# ---------- 目录 ----------
OUTPUT_DIR=./output
UPLOAD_DIR=./uploads
```

### 设备选择

| DEVICE 值 | 行为 |
|-----------|------|
| `auto` | 自动检测 GPU，有则用 CUDA，无则 CPU |
| `cuda` | 强制使用 GPU（无 GPU 时启动报错） |
| `cpu` | 强制使用 CPU |

### LLM 后端切换

**Ollama（本地，推荐）**:
```ini
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```
需要先在 https://ollama.com 下载并运行 Ollama，然后拉取模型：
```bash
ollama pull llama3.2
```

**OpenAI（云端）**:
```ini
LLM_PROVIDER=openai
LLM_API_KEY=sk-your-key-here
LLM_MODEL=gpt-4o-mini
```

---

## 使用指南

### Web 界面操作

1. **上传视频**
   - 点击"选择视频文件"或拖拽视频到上传区域
   - 支持格式: MP4 / AVI / MOV / MKV / WebM / FLV / WMV
   - 最大 500MB

2. **选择分析选项**
   - 语音转文字：提取视频中的对话/语音
   - 关键帧提取：自动检测场景切换点
   - 目标检测：识别画面中的物体
   - 场景理解：分析画面场景类别
   - 智能摘要：生成结构化视频摘要
   - 关键帧数：提取的关键帧数量（1-50）

3. **查看进度**
   - 进度条和百分比实时显示
   - 每个分析阶段都有详细状态提示
   - 分析完成后自动展示结果

4. **查看结果标签页**
   - **概览**: 视频基本信息（时长、分辨率、帧率等）
   - **语音文字**: 按时间分段的语音识别文本
   - **关键帧**: 场景切换截图，可切换带标注/不带标注版本
   - **实时预览**: MJPEG 视频流，物体实时检测标注
   - **目标检测**: 检测到的物体列表（类别、置信度、位置）
   - **场景**: 每帧场景分类和描述
   - **摘要**: 结构化视频摘要（标题、话题、引用、实体等）

### 实时预览功能

在"实时预览"标签页中：
- 点击 **开始预览** 启动视频推流
- 视频自动从开头播放，每帧进行实时目标检测
- 检测框用不同颜色区分物体类别
- 左上角显示当前帧号和检测数量
- 可通过"跳帧"选项调节检测密度（跳帧数越高越流畅）
- 点击 **停止预览** 断开推流

### API 调用示例

```python
import httpx

# 上传并分析视频
with open("video.mp4", "rb") as f:
    resp = httpx.post(
        "http://localhost:8000/api/v1/analyze",
        files={"file": f},
        data={
            "enable_transcription": "true",
            "enable_keyframes": "true",
            "enable_object_detection": "true",
            "enable_scene_description": "true",
            "enable_summary": "true",
            "max_keyframes": "10",
        },
    )
task_id = resp.json()["task_id"]

# 轮询分析结果
import time
while True:
    resp = httpx.get(f"http://localhost:8000/api/v1/analyze/{task_id}")
    data = resp.json()
    if data["status"] == "completed":
        print("分析完成:", data["summary"]["overall_description"])
        break
    elif data["status"] == "failed":
        print("失败:", data["error"])
        break
    time.sleep(2)
```

---

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | Web 操作界面 |
| POST | `/api/v1/analyze` | 上传并启动视频分析 |
| GET | `/api/v1/analyze/{task_id}` | 获取分析结果 |
| GET | `/api/v1/analyze/{task_id}/status` | 查询任务状态 |
| GET | `/api/v1/analyze/{task_id}/frames/{index}` | 获取关键帧图片 |
| GET | `/api/v1/analyze/{task_id}/frames/{index}/annotated` | 获取带标注的关键帧 |
| GET | `/api/v1/analyze/{task_id}/preview` | 实时视频预览流 (MJPEG) |
| DELETE | `/api/v1/analyze/{task_id}` | 删除任务及文件 |
| GET | `/api/v1/health` | 健康检查 |

> 详细 API 文档可在启动后访问 **http://localhost:8000/docs** 查看（Swagger UI）。

---

## 注意事项

### 首次运行

1. **模型下载** — 首次启动需要下载 AI 模型文件（约 1GB），请确保网络畅通。如果网络受限，系统已配置离线模式，可将模型缓存目录从有网环境拷贝到 `~/.cache/` 下。

2. **Ollama 安装** — 使用摘要功能需要自行安装 Ollama。Web 界面和视频分析本身无需 Ollama 即可工作，未安装时摘要会降级为基础规则方案。

### GPU 相关

3. **cuDLL 兼容性** — 系统同时需要 cuDNN 9（PyTorch 自带）和 cuDNN 8（手动安装），已配置自动加载路径。如果启动时出现 DLL 加载错误，检查 `torch\lib` 目录是否包含 cuDNN 8 的 DLL 文件。

4. **GPU 内存** — 同时加载多个模型（Whisper + YOLO + CLIP）约需 3-4GB GPU 显存。如果 GPU 显存不足，可在 `.env` 中设置 `DEVICE=cpu` 回退到 CPU 模式。

5. **热重载局限** — 开发模式（默认）使用热重载，但频繁热重载可能导致进程不稳定。如果遇到异常，手动重启服务即可。

### 性能优化

6. **检测速度** — 实时预览的检测速度受 GPU 性能和跳帧数影响。跳帧数设为 2-3 可在流畅度和检测密度之间取得平衡。

7. **视频大小** — 建议上传分辨率不超过 1080p、时长不超过 30 分钟的视频。过长视频会显著增加分析和 GPU 显存占用。

8. **音频格式** — 语音识别支持大多数常见编解码器（AAC、MP3、PCM 等）。极端压缩格式可能影响识别准确率。

### 存储

9. **磁盘空间** — 分析结果存储在 `./output/{task_id}/` 目录。每次分析约需视频大小 2-3 倍的临时空间（原始视频 + 关键帧图片 + 标注图）。建议定期清理不再需要的任务。

10. **文件清理** — 通过 Web 界面或 DELETE API 删除任务时，系统会自动清理相关文件。不要手动删除 `uploads/` 或 `output/` 中的文件，以免导致状态不一致。

### 安全

11. **端口暴露** — 默认监听 `0.0.0.0:8000`（所有网络接口），局域网内其他设备也可访问。仅限内网或本地使用，如需暴露到外网请添加认证代理。

12. **文件上传** — 上传限制 500MB。系统仅对文件后缀做格式校验，请勿上传非视频文件。

---

## 常见问题

### Q: 服务启动后浏览器打不开 http://localhost:8000？
A: 检查是否有其他程序占用 8000 端口，或修改 `.env` 中 `PORT` 值。运行 `netstat -ano | findstr 8000` 查看端口状态。

### Q: 分析进度卡在某个阶段不动？
A: 查看终端日志定位问题。常见原因：
- 语音识别：音频格式不兼容或 cuDNN 加载失败
- 关键帧提取：视频编码不兼容（尝试用格式工厂转换）
- 摘要生成：Ollama 未运行或模型未拉取

### Q: 如何切换到 CPU 模式？
A: 修改 `.env` 文件 `DEVICE=cpu`，重启服务。

### Q: GPU 显示可用但模型加载到 CPU？
A: 检查终端日志是否有 cuDLL 错误。运行 `python -c "import torch; print(torch.cuda.is_available())"` 确认 PyTorch 能识别 GPU。

### Q: 如何更新 AI 模型？
A: 修改 `.env` 中 `WHISPER_MODEL`（如 `small`/`medium`/`large`）或 `YOLO_MODEL`（如 `yolov8m.pt`/`yolov8l.pt`）后重启服务，系统会自动下载新版本。注意更大模型需要更多 GPU 内存。

### Q: 分析结果中的检测框位置不准确？
A: YOLOv8 nano 是轻量模型，精度相对有限。如需更高精度可升级到 `yolov8m.pt` 或 `yolov8l.pt`。

---

## 项目结构

```
Video1NLU/
├── app/                        # 应用代码
│   ├── __init__.py
│   ├── config.py               # 配置管理（.env 读取）
│   ├── main.py                 # FastAPI 应用入口
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py           # API 路由定义
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py          # Pydantic 数据模型
│   ├── modules/
│   │   ├── __init__.py
│   │   ├── video_processor.py  # 视频解码/音频提取
│   │   ├── speech_recognizer.py # 语音转文字
│   │   ├── keyframe_extractor.py # 关键帧提取
│   │   ├── object_detector.py  # 目标检测（含中文标注）
│   │   ├── visual_analyzer.py  # 场景分类与描述
│   │   └── summarizer.py       # 内容摘要生成
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── analysis_pipeline.py # 分析管线编排
│   └── static/
│       ├── index.html           # Web 操作界面
│       ├── style.css            # 样式表
│       └── app.js               # 前端交互逻辑
├── .env                        # 环境变量配置
├── .env.example                # 环境变量模板
├── run.py                      # 服务启动入口
├── health_check.py             # API 端点自检脚本
└── README.md                   # 本文件
```
