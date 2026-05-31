"""
Video1NLU 配置管理模块

通过 pydantic-settings 从环境变量或 .env 文件读取配置。
支持 Ollama / OpenAI 两种 LLM 后端切换，自动检测 CUDA GPU。
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """
    应用配置类
    
    所有配置项均可通过环境变量或 .env 文件覆盖。
    优先级: 环境变量 > .env 文件 > 默认值
    """

    # ---------- 服务器配置 ----------
    host: str = "0.0.0.0"          # 监听地址
    port: int = 8000               # 监听端口

    # ---------- LLM 大模型配置 ----------
    llm_provider: str = "ollama"   # LLM 提供商: ollama / openai
    llm_api_key: Optional[str] = None   # OpenAI API Key
    llm_api_base: str = "https://api.openai.com/v1"  # OpenAI API 地址
    llm_model: str = "gpt-4o-mini"       # OpenAI 模型名称

    # ---------- Ollama 本地模型配置 ----------
    ollama_base_url: str = "http://localhost:11434"   # Ollama 服务地址
    ollama_model: str = "llama3.2"                    # Ollama 模型名称

    # ---------- AI 模型配置 ----------
    whisper_model: str = "base"      # 语音识别模型 (tiny/base/small/medium/large)
    yolo_model: str = "yolov8n.pt"   # YOLO 目标检测模型 (n/s/m/l/x)
    device: str = "auto"             # 运行设备: auto / cpu / cuda

    # ---------- 目录配置 ----------
    output_dir: str = "./output"     # 分析结果输出目录
    upload_dir: str = "./uploads"    # 视频上传目录

    @property
    def effective_device(self) -> str:
        """返回实际使用的设备（自动检测 CUDA）"""
        if self.device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return self.device

    @property
    def gpu_info(self) -> str:
        """获取 GPU 信息（用于启动时显示）"""
        if self.effective_device == "cpu":
            return "CPU"
        try:
            import torch
            name = torch.cuda.get_device_name(0)
            count = torch.cuda.device_count()
            return f"{name} (x{count})"
        except Exception:
            return "CUDA"

    class Config:
        # 指定环境变量文件路径和编码
        env_file = ".env"
        env_file_encoding = "utf-8"


# 全局单例配置实例
settings = Settings()
