"""
分析管线模块

编排整个视频分析流程：从上传视频到输出完整分析报告，
依次调用各个子模块（语音识别、关键帧提取、目标检测、
场景分析、内容摘要），支持异步执行和进度跟踪。
新增详细进度上报（阶段名、当前帧、详情信息）和
标注帧生成功能。
"""
import uuid
import asyncio
import shutil
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

import cv2

from app.config import settings
from app.models.schemas import (
    AnalysisResult,
    AnalysisRequest,
    AnalysisStatus,
    VideoInfo,
    TaskStatus,
)
from app.modules.video_processor import VideoProcessor
from app.modules.speech_recognizer import SpeechRecognizer
from app.modules.keyframe_extractor import KeyFrameExtractor
from app.modules.object_detector import ObjectDetector
from app.modules.visual_analyzer import VisualAnalyzer
from app.modules.summarizer import ContentSummarizer


STAGES = [
    "初始化",
    "读取视频信息",
    "语音转文字",
    "提取关键帧",
    "目标检测",
    "场景分析",
    "生成摘要",
    "完成",
]


class AnalysisPipeline:
    """视频分析管线，管理任务生命周期和执行流程"""

    def __init__(self):
        self._tasks: dict[str, AnalysisResult] = {}
        self._file_paths: dict[str, str] = {}
        self._annotated_frames: dict[str, dict[int, str]] = {}
        self._executor = ThreadPoolExecutor(max_workers=2)

    def register_file(self, task_id: str, file_path: str):
        self._file_paths[task_id] = file_path

    def get_file_path(self, task_id: str) -> Optional[str]:
        return self._file_paths.get(task_id)

    def create_task(self) -> str:
        task_id = str(uuid.uuid4())
        self._tasks[task_id] = AnalysisResult(
            task_id=task_id,
            status=AnalysisStatus.PENDING,
        )
        self._annotated_frames[task_id] = {}
        return task_id

    def get_task(self, task_id: str) -> Optional[AnalysisResult]:
        return self._tasks.get(task_id)

    def get_annotated_frame_path(self, task_id: str, frame_index: int) -> Optional[str]:
        paths = self._annotated_frames.get(task_id)
        if paths is None:
            return None
        return paths.get(frame_index)

    def get_task_status(self, task_id: str) -> Optional[TaskStatus]:
        result = self._tasks.get(task_id)
        if result is None:
            return None
        return TaskStatus(
            task_id=result.task_id,
            status=result.status,
            progress=result.progress,
            stage=result.progress_stage,
            message=result.progress_message if result.progress_message else None,
        )

    def run_analysis(
        self,
        video_path: str,
        request: AnalysisRequest,
        task_id: str,
    ):
        """执行完整的视频分析流程（在后台线程中运行）"""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        video_processor = None
        result = None

        try:
            result = self._tasks[task_id]
            result.status = AnalysisStatus.PROCESSING

            output_dir = Path(settings.output_dir) / task_id
            output_dir.mkdir(parents=True, exist_ok=True)
            frames_dir = output_dir / "frames"
            frames_dir.mkdir(exist_ok=True)

            # ---- 1. 读取视频信息 ----
            result.progress_stage = "读取视频信息"
            video_processor = VideoProcessor(video_path)
            video_info_data = video_processor.get_video_info()
            result.video_info = VideoInfo(**video_info_data)
            result.total_frames = video_info_data["total_frames"]
            self._update_progress(result, 0.05, "视频信息读取完成")

            # ---- 2. 语音转文字 ----
            transcription = None
            if request.enable_transcription and video_info_data["has_audio"]:
                result.progress_stage = "语音转文字"
                self._update_progress(result, 0.08, "正在提取音频...")
                audio_path = video_processor.extract_audio(str(output_dir))

                self._update_progress(result, 0.12, "正在进行语音识别...")
                recognizer = SpeechRecognizer()
                transcription = recognizer.transcribe(
                    audio_path,
                    language=request.language,
                )
                result.transcription = transcription
                self._update_progress(
                    result, 0.25,
                    f"语音识别完成，共 {len(transcription.segments)} 段",
                )

            # ---- 3. 提取关键帧 ----
            all_keyframes = []
            if request.enable_keyframes:
                result.progress_stage = "提取关键帧"
                extractor = KeyFrameExtractor(video_processor)
                all_final = []
                for progress, frames in extractor.extract_by_scene_change(
                    str(frames_dir),
                    max_frames=request.max_keyframes,
                ):
                    pct = 0.25 + progress * 0.15
                    self._update_progress(
                        result, pct,
                        f"已提取 {len(frames)} 帧关键帧...",
                    )
                    all_final = frames

                # 生成器结束后的 all_final 已是完整列表，直接使用
                all_keyframes = [(kf.timestamp, kf.image_path) for kf in all_final]
                result.key_frames = all_final
                self._update_progress(
                    result, 0.40,
                    f"关键帧提取完成，共 {len(all_keyframes)} 帧",
                )

            # ---- 4. 目标检测 ----
            objects_detected = []
            if request.enable_object_detection and all_keyframes:
                result.progress_stage = "目标检测"
                detector = ObjectDetector()
                kf_paths = [p for _, p in all_keyframes]
                kf_times = [t for t, _ in all_keyframes]
                total_kf = len(kf_paths)

                all_detections = []
                seen_objects = set()
                annot_dir = output_dir / "annotated"
                annot_dir.mkdir(exist_ok=True)

                for idx, (img_path, timestamp) in enumerate(zip(kf_paths, kf_times)):
                    frame = cv2.imread(img_path)
                    if frame is None:
                        continue

                    result.current_frame = idx + 1
                    pct = 0.40 + (idx / total_kf) * 0.20
                    self._update_progress(
                        result, pct,
                        f"正在检测第 {idx+1}/{total_kf} 帧...",
                    )

                    detections = detector.detect_frame(frame)
                    frame_detections = []
                    for det in detections:
                        obj_key = f"{det['label']}_{det['confidence']:.2f}"
                        if obj_key not in seen_objects:
                            seen_objects.add(obj_key)
                            all_detections.append(
                                {
                                    "label": det["label"],
                                    "confidence": det["confidence"],
                                    "bbox": det["bbox"],
                                    "timestamp": timestamp,
                                }
                            )
                        frame_detections.append(det)

                    # 生成标注帧并保存
                    annotated = detector.annotate_frame(frame, frame_detections)
                    annot_path = str(annot_dir / f"annotated_{idx:04d}.jpg")
                    cv2.imwrite(annot_path, annotated)
                    self._annotated_frames[task_id][idx] = annot_path

                # 转换回 DetectedObject 模型
                from app.models.schemas import DetectedObject as DO
                objects_detected = [
                    DO(**d) for d in all_detections
                ]
                result.objects_detected = objects_detected
                self._update_progress(
                    result, 0.60,
                    f"目标检测完成，检测到 {len(objects_detected)} 个目标",
                )

            # ---- 5. 场景理解 ----
            scene_descriptions = []
            if request.enable_scene_description and all_keyframes:
                result.progress_stage = "场景分析"
                self._update_progress(result, 0.65, "正在进行场景分析...")
                analyzer = VisualAnalyzer()
                kf_paths = [p for _, p in all_keyframes]
                kf_times = [t for t, _ in all_keyframes]
                scene_descriptions = analyzer.analyze_keyframes(
                    kf_paths, kf_times, objects_detected
                )
                result.scene_descriptions = scene_descriptions
                self._update_progress(result, 0.75, "场景分析完成")

            # ---- 6. 生成内容摘要 ----
            if request.enable_summary:
                result.progress_stage = "生成摘要"
                self._update_progress(result, 0.80, "正在生成内容摘要...")
                summarizer = ContentSummarizer()
                summary = summarizer.summarize(
                    result.video_info,
                    transcription,
                    scene_descriptions,
                    objects_detected,
                )
                result.summary = summary
                self._update_progress(result, 0.95, "摘要生成完成")

            result.status = AnalysisStatus.COMPLETED
            result.progress_stage = "完成"
            self._update_progress(result, 1.0, "分析完成!")

        except Exception as e:
            if result is not None:
                result.status = AnalysisStatus.FAILED
                result.error = str(e)
                try:
                    self._update_progress(result, 0.0, f"分析失败: {str(e)}")
                except Exception:
                    pass
        finally:
            if video_processor is not None:
                video_processor.close()
            loop.close()

    def _update_progress(
        self, result: AnalysisResult, progress: float, message: str
    ):
        """更新任务进度"""
        result.progress = progress
        result.progress_message = message
        print(f"[{result.task_id[:8]}] [{result.progress_stage}] {progress*100:.0f}% - {message}")

    def start_analysis(
        self,
        video_path: str,
        request: AnalysisRequest,
        task_id: str,
    ):
        """在后台线程中异步启动分析任务"""
        self._executor.submit(self.run_analysis, video_path, request, task_id)

    def cleanup_task(self, task_id: str):
        """清理任务相关资源"""
        if task_id in self._tasks:
            output_dir = Path(settings.output_dir) / task_id
            if output_dir.exists():
                shutil.rmtree(output_dir, ignore_errors=True)
            del self._tasks[task_id]
        if task_id in self._file_paths:
            file_path = Path(self._file_paths[task_id])
            if file_path.exists():
                file_path.unlink(missing_ok=True)
            del self._file_paths[task_id]
        if task_id in self._annotated_frames:
            del self._annotated_frames[task_id]


# 全局单例管线实例
pipeline = AnalysisPipeline()
