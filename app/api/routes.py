"""
API 路由模块

定义所有 RESTful API 端点，包括视频上传分析、
任务状态查询、结果获取、关键帧查看和任务删除。
"""
import uuid
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from typing import Optional

from app.models.schemas import AnalysisRequest, AnalysisStatus
from app.pipeline.analysis_pipeline import pipeline
from app.config import settings

# 创建 API 路由器，所有接口以 /api/v1 为前缀
router = APIRouter(prefix="/api/v1", tags=["视频分析"])

# 允许上传的视频格式
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 最大文件大小 500MB


def validate_video(filename: str) -> bool:
    """检查文件名是否为允许的视频格式"""
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS


@router.post("/analyze", status_code=202, summary="上传并分析视频")
async def analyze_video(
    file: UploadFile = File(..., description="视频文件，支持 mp4/avi/mov/mkv/webm/flv/wmv 格式，最大 500MB"),
    enable_transcription: bool = Form(True, description="是否启用语音转文字"),
    enable_keyframes: bool = Form(True, description="是否提取关键帧"),
    enable_object_detection: bool = Form(True, description="是否检测目标对象"),
    enable_scene_description: bool = Form(True, description="是否分析画面场景"),
    enable_summary: bool = Form(True, description="是否生成智能摘要"),
    max_keyframes: int = Form(10, description="最大关键帧数量（1-50）"),
    language: Optional[str] = Form(None, description="指定语音语言代码，如 zh/en/ja，不填则自动检测"),
):
    """
    上传视频并启动智能分析

    支持 mp4/avi/mov/mkv/webm/flv/wmv 格式，
    最大 500MB。分析在后台异步执行，返回 task_id 供后续查询。
    """
    # 验证文件格式
    if not validate_video(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"不支持的视频格式，允许: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # 保存上传文件到 uploads 目录
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_ext = Path(file.filename).suffix
    unique_filename = f"{uuid.uuid4()}{file_ext}"
    file_path = upload_dir / unique_filename

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="文件过大，最大允许 500MB",
        )

    with open(file_path, "wb") as f:
        f.write(content)

    # 创建分析任务
    task_id = pipeline.create_task()
    pipeline.register_file(task_id, str(file_path))

    # 封装请求参数
    request = AnalysisRequest(
        enable_transcription=enable_transcription,
        enable_keyframes=enable_keyframes,
        enable_object_detection=enable_object_detection,
        enable_scene_description=enable_scene_description,
        enable_summary=enable_summary,
        max_keyframes=max_keyframes,
        language=language,
    )

    # 在后台启动分析
    pipeline.start_analysis(str(file_path), request, task_id)

    return JSONResponse(
        content={
            "task_id": task_id,
            "status": AnalysisStatus.PROCESSING.value,
            "message": "视频分析已启动",
        },
        status_code=202,
    )


@router.get("/analyze/{task_id}", summary="获取分析结果")
async def get_analysis_result(task_id: str):
    """
    获取视频分析完整结果

    包含视频信息、语音识别文本、关键帧列表、检测到的目标、
    场景描述和内容摘要。任务处理中时返回当前进度。
    """
    result = pipeline.get_task(task_id)
    if result is None:
        raise HTTPException(status_code=404, detail="任务不存在")

    return JSONResponse(content=result.model_dump())


@router.get("/analyze/{task_id}/status", summary="查询任务状态")
async def get_analysis_status(task_id: str):
    """查询视频分析任务的当前处理状态"""
    status = pipeline.get_task_status(task_id)
    if status is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return JSONResponse(content=status.model_dump())


@router.get("/analyze/{task_id}/frames/{frame_index}", summary="获取关键帧图片")
async def get_keyframe(task_id: str, frame_index: int):
    """
    获取指定关键帧的图像文件

    frame_index 从 0 开始，对应关键帧列表中的序号。
    返回 JPEG 格式的图片。
    """
    result = pipeline.get_task(task_id)
    if result is None:
        raise HTTPException(status_code=404, detail="任务不存在")

    if frame_index < 0 or frame_index >= len(result.key_frames):
        raise HTTPException(status_code=404, detail="关键帧不存在")

    frame = result.key_frames[frame_index]
    if not Path(frame.image_path).exists():
        raise HTTPException(status_code=404, detail="关键帧文件不存在")

    return FileResponse(
        frame.image_path,
        media_type="image/jpeg",
        filename=f"keyframe_{frame.timestamp:.2f}s.jpg",
    )


@router.get("/analyze/{task_id}/frames/{frame_index}/annotated", summary="获取带标注的关键帧图片")
async def get_annotated_keyframe(task_id: str, frame_index: int):
    """
    获取带目标检测标注框的关键帧图片

    在原图上绘制检测框、目标类别和置信度，
    用于可视化目标检测结果。
    """
    result = pipeline.get_task(task_id)
    if result is None:
        raise HTTPException(status_code=404, detail="任务不存在")

    if frame_index < 0 or frame_index >= len(result.key_frames):
        raise HTTPException(status_code=404, detail="关键帧不存在")

    annot_path = pipeline.get_annotated_frame_path(task_id, frame_index)
    if annot_path is None or not Path(annot_path).exists():
        raise HTTPException(status_code=404, detail="标注帧文件不存在，请确认已启用目标检测")

    return FileResponse(
        annot_path,
        media_type="image/jpeg",
        filename=f"annotated_{frame.timestamp:.2f}s.jpg",
    )


@router.get("/analyze/{task_id}/preview", summary="实时视频预览流（MJPEG）")
async def video_preview_stream(
    task_id: str,
    max_width: int = Query(854, description="输出画面最大宽度"),
    frame_skip: int = Query(1, description="跳帧数（0=逐帧，1=跳1帧处理一帧...）"),
):
    """
    获取带实时目标检测标注的视频预览 MJPEG 流

    返回 multipart/x-mixed-replace 格式的 MJPEG 视频流，
    每帧经过 YOLOv8 实时检测，标注目标类别（中文）、
    置信度和检测框。适用于浏览器 <img> 标签直接显示。
    """
    # 获取视频文件路径
    file_path = pipeline.get_file_path(task_id)
    if file_path is None or not Path(file_path).exists():
        raise HTTPException(status_code=404, detail="视频文件不存在或任务ID无效")

    from app.modules.object_detector import ObjectDetector
    detector = ObjectDetector()

    return StreamingResponse(
        detector.generate_stream_frames(
            file_path,
            max_width=max_width,
            frame_skip=frame_skip,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "X-Accel-Buffering": "no",
        },
    )


@router.delete("/analyze/{task_id}", summary="删除分析任务")
async def delete_analysis(task_id: str):
    """
    删除分析任务及其相关文件

    清理输出目录和上传的视频文件。
    """
    result = pipeline.get_task(task_id)
    if result is None:
        raise HTTPException(status_code=404, detail="任务不存在")

    pipeline.cleanup_task(task_id)

    return JSONResponse(content={"message": "任务已删除"})


@router.get("/health", summary="健康检查")
async def health_check():
    """服务健康检查接口"""
    return JSONResponse(content={"status": "healthy", "service": "Video1NLU"})
