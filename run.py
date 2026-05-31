#!/usr/bin/env python3
"""
Video1NLU 应用程序入口

启动命令:
    python run.py

启动后访问 http://localhost:8000 即可查看 API 文档
"""
import os
# 离线模式：HuggingFace 模型已本地缓存，跳过联网校验
os.environ.setdefault("HF_HUB_DISABLE_SSL_VERIFY", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

# 将 PyTorch 的 cuDNN DLL 目录加入系统 PATH（子进程继承，ctranslate2 需要 cuDNN 8）
_torch_lib = os.path.join(
    os.path.dirname(os.__file__), "site-packages", "torch", "lib"
)
if os.path.isdir(_torch_lib):
    os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")

import uvicorn
from app.config import settings

if __name__ == "__main__":
    print("=" * 60)
    print("  Video1NLU - Video Content Intelligent Analysis")
    print("  Video 内容智能分析与关键信息提取系统")
    print("=" * 60)
    print(f"\n  服务地址: http://{settings.host}:{settings.port}")
    print(f"  API文档:  http://{settings.host}:{settings.port}/docs")
    print(f"  当前LLM:  {settings.llm_provider} ({settings.ollama_model if settings.llm_provider == 'ollama' else settings.llm_model})")
    print(f"  运行设备:  {settings.effective_device.upper()} ({settings.gpu_info})")
    print(f"\n  上传目录:  {settings.upload_dir}")
    print(f"  输出目录:  {settings.output_dir}")
    print("\n" + "=" * 60)

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        # 排除非源码文件的监控，避免不必要的热重载
        reload_excludes=["*.pyc", "health_check.py", ".venv/*"],
    )
