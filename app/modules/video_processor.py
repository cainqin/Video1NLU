"""
视频处理器模块

封装 OpenCV 和 MoviePy 的视频读写操作，
提供视频信息获取、音频提取、帧读取等功能。
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Optional


class VideoProcessor:
    """视频文件处理器，封装底层音视频操作"""

    def __init__(self, video_path: str):
        self.video_path = Path(video_path)        # 视频文件路径
        self.cap: Optional[cv2.VideoCapture] = None  # OpenCV 视频捕获对象

    def open(self):
        """打开视频文件，准备读取帧"""
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise ValueError(f"无法打开视频文件: {self.video_path}")

    def close(self):
        """释放视频资源"""
        if self.cap:
            self.cap.release()
            self.cap = None

    def get_video_info(self) -> dict:
        """
        获取视频基本信息
        
        返回:
            dict: 包含文件名、时长、分辨率、帧率、总帧数、是否有音频
        """
        if not self.cap:
            self.open()
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        has_audio = self._check_audio()

        return {
            "filename": self.video_path.name,
            "duration": round(duration, 2),
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "has_audio": has_audio,
        }

    def _check_audio(self) -> bool:
        """检查视频文件是否包含音轨"""
        try:
            from moviepy.video.io.VideoFileClip import VideoFileClip
            clip = VideoFileClip(str(self.video_path))
            has_audio = clip.audio is not None
            clip.close()
            return has_audio
        except Exception:
            return False

    def read_frame_at(self, timestamp: float) -> Optional[np.ndarray]:
        """
        读取指定时间点的视频帧
        
        参数:
            timestamp: 时间点（秒）
        返回:
            帧图像 (numpy array) 或 None（读取失败）
        """
        if not self.cap:
            self.open()
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        frame_idx = int(timestamp * fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        if ret:
            return frame
        return None

    def extract_audio(self, output_path: str, audio_format: str = "wav") -> str:
        """
        从视频中提取音频并保存为文件
        
        参数:
            output_path: 输出目录路径
            audio_format: 音频格式（默认 wav）
        返回:
            音频文件的完整路径
        抛出:
            ValueError: 视频没有音轨时
        """
        from moviepy.video.io.VideoFileClip import VideoFileClip
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        audio_path = output_path / f"{self.video_path.stem}.{audio_format}"
        if audio_path.exists():
            return str(audio_path)

        clip = VideoFileClip(str(self.video_path))
        if clip.audio is None:
            clip.close()
            raise ValueError("视频文件中没有检测到音轨")

        clip.audio.write_audiofile(str(audio_path), logger=None)
        clip.close()
        return str(audio_path)

    def get_total_frames(self) -> int:
        """获取视频总帧数"""
        if not self.cap:
            self.open()
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def get_fps(self) -> float:
        """获取视频帧率"""
        if not self.cap:
            self.open()
        return self.cap.get(cv2.CAP_PROP_FPS)

    def __enter__(self):
        """上下文管理器入口"""
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口，自动释放资源"""
        self.close()
