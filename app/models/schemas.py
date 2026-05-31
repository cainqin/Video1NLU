"""
Video1NLU 数据模型定义

定义所有 API 请求/响应的 Pydantic 数据模型，
包括视频信息、语音识别结果、关键帧、目标检测、
场景描述和综合分析报告等结构化数据。
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum


class AnalysisStatus(str, Enum):
    """分析任务状态枚举"""
    PENDING = "pending"          # 等待处理
    PROCESSING = "processing"    # 正在处理
    COMPLETED = "completed"      # 处理完成
    FAILED = "failed"            # 处理失败


class VideoInfo(BaseModel):
    """视频基本信息"""
    filename: str                # 文件名
    duration: float              # 视频时长（秒）
    width: int                   # 画面宽度（像素）
    height: int                  # 画面高度（像素）
    fps: float                   # 帧率
    total_frames: int            # 总帧数
    has_audio: bool              # 是否包含音轨


class TranscriptionSegment(BaseModel):
    """语音识别片段（带时间戳）"""
    start: float                 # 开始时间（秒）
    end: float                   # 结束时间（秒）
    text: str                    # 识别文本
    confidence: Optional[float] = None   # 置信度


class TranscriptionResult(BaseModel):
    """语音识别完整结果"""
    language: str                # 识别语言
    segments: List[TranscriptionSegment]   # 分段文本列表
    full_text: str               # 完整文本


class KeyFrame(BaseModel):
    """视频关键帧"""
    index: int                   # 帧序号
    timestamp: float             # 时间戳（秒）
    image_path: str              # 图片文件路径
    description: Optional[str] = None   # 场景描述


class DetectedObject(BaseModel):
    """检测到的目标对象"""
    label: str                   # 目标类别名称
    confidence: float            # 检测置信度 (0-1)
    bbox: List[float]            # 边界框坐标 [x1, y1, x2, y2]
    timestamp: float             # 所在帧的时间戳


class SceneDescription(BaseModel):
    """场景描述"""
    timestamp: float             # 时间戳（秒）
    description: str             # 场景文字描述
    objects: List[DetectedObject]   # 该场景中检测到的对象


class VideoSummary(BaseModel):
    """视频内容摘要"""
    title: str                   # 标题
    duration_info: str           # 时长信息
    overall_description: str     # 总体描述
    key_topics: List[str]        # 关键话题列表
    important_quotes: List[str]  # 重要引用/语录
    action_items: List[str]      # 行动项/要点
    main_entities: List[str]     # 主要实体（人物/地点/事物）


class AnalysisResult(BaseModel):
    """综合分析结果（完整的任务输出）"""
    task_id: str                 # 任务ID
    status: AnalysisStatus       # 任务状态
    progress: float = 0.0        # 处理进度 (0-1)
    progress_stage: str = ""     # 当前处理阶段名称
    progress_message: str = ""   # 当前处理详情信息
    current_frame: int = 0       # 当前处理的帧序号
    total_frames: int = 0        # 视频总帧数
    video_info: Optional[VideoInfo] = None              # 视频信息
    transcription: Optional[TranscriptionResult] = None  # 语音识别结果
    key_frames: List[KeyFrame] = []                      # 关键帧列表
    objects_detected: List[DetectedObject] = []          # 检测到的目标列表
    scene_descriptions: List[SceneDescription] = []      # 场景描述列表
    summary: Optional[VideoSummary] = None               # 内容摘要
    error: Optional[str] = None         # 错误信息（失败时填充）


class AnalysisRequest(BaseModel):
    """分析请求参数"""
    enable_transcription: bool = True          # 启用语音转文字
    enable_keyframes: bool = True              # 启用关键帧提取
    enable_object_detection: bool = True       # 启用目标检测
    enable_scene_description: bool = True      # 启用场景描述
    enable_summary: bool = True                # 启用内容摘要
    max_keyframes: int = Field(default=10, ge=1, le=50)   # 最大关键帧数量
    language: Optional[str] = None             # 指定语音语言（None=自动检测）


class TaskStatus(BaseModel):
    """任务状态查询结果"""
    task_id: str                 # 任务ID
    status: AnalysisStatus       # 任务状态
    progress: float = 0.0        # 处理进度 (0-1)
    stage: str = ""              # 当前处理阶段
    message: Optional[str] = None   # 状态提示信息
