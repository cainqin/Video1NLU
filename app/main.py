"""
Video1NLU FastAPI 应用入口

创建 FastAPI 应用实例，配置跨域中间件，注册路由，
挂载静态文件目录，提供 Web 操作界面。
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.api.routes import router
from app.config import settings

# 创建 FastAPI 应用实例
app = FastAPI(
    title="Video1NLU - 视频内容智能分析与关键信息提取系统",
    description="基于多模态 AI 的视频智能分析系统，支持语音转文字、"
    "关键帧提取、目标检测、场景理解和多模态内容摘要等功能。"
    "上传视频后自动提取结构化信息，生成全面的分析报告。",
    version="1.0.0",
    contact={
        "name": "Video1NLU",
        "description": "视频内容智能分析服务",
    },
)

# 配置跨域访问（允许所有来源，方便前端开发调试）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册 API 路由
app.include_router(router)

# 挂载静态文件目录
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/")
async def root():
    """根路径返回 Web 操作页面"""
    return FileResponse("app/static/index.html")


@app.on_event("startup")
async def startup():
    """应用启动时自动创建上传和输出目录"""
    import os
    os.makedirs(settings.upload_dir, exist_ok=True)
    os.makedirs(settings.output_dir, exist_ok=True)
