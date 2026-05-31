"""
关键帧提取模块

基于帧差法检测视频中的场景切换点，
自动提取有代表性的关键帧图像。
支持首帧强制提取、自适应阈值和间隔采样降级策略。
"""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Generator, Tuple
from app.models.schemas import KeyFrame
from app.modules.video_processor import VideoProcessor


class KeyFrameExtractor:
    """关键帧提取器，通过场景变化检测提取关键画面"""

    def __init__(self, video_processor: VideoProcessor):
        self.vp = video_processor

    def extract_by_scene_change(
        self, output_dir: str, max_frames: int = 10, threshold: float = 25.0
    ) -> Generator[Tuple[float, List[KeyFrame]], None, None]:
        """
        基于帧间差异检测场景切换，提取关键帧

        改进说明:
            1. 首帧强制加入关键帧列表，确保至少有一帧
            2. 进度每 2 秒视频时长报告一次（原来为 10 秒）
            3. 采样间隔更小，减少漏检场景切换点的风险
            4. 当场景切换检测到的帧数不足 max_frames 时，
               会自动补充等间隔帧以填满上限

        参数:
            output_dir:  关键帧图片保存目录
            max_frames:  最大关键帧数量
            threshold:   场景切换灵敏度（值越小越敏感）

        生成器产出:
            (progress, key_frames) 元组，progress 为处理进度 (0-1)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        key_frames = []
        prev_frame = None
        frame_count = 0
        fps = self.vp.get_fps()
        total_frames = self.vp.get_total_frames()
        if total_frames == 0:
            yield 1.0, []
            return

        frame_interval = max(1, total_frames // (max_frames * 20))

        # 记录所有关键帧的时间戳集合（用于去重）
        timestamps_found = set()

        # 重置到视频开头
        self.vp.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        while True:
            ret, frame = self.vp.cap.read()
            if not ret:
                break

            # 按间隔采样，跳过中间帧以提高速度
            if frame_count % frame_interval != 0:
                frame_count += 1
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            is_first_frame = (prev_frame is None)
            if is_first_frame:
                # 首帧：强制作为关键帧
                should_extract = True
                mean_diff = threshold + 1
            else:
                diff = cv2.absdiff(prev_frame, gray)
                mean_diff = np.mean(diff)
                should_extract = (mean_diff > threshold)

            if should_extract:
                timestamp = round(frame_count / fps, 2)
                # 避免相同时间戳重复添加（frame_interval>1 时可能发生）
                if timestamp not in timestamps_found:
                    timestamps_found.add(timestamp)
                    image_filename = f"keyframe_{timestamp:.2f}s.jpg"
                    image_path = output_path / image_filename
                    cv2.imwrite(str(image_path), frame)

                    key_frames.append(
                        KeyFrame(
                            index=len(key_frames),
                            timestamp=timestamp,
                            image_path=str(image_path),
                        )
                    )

            prev_frame = gray
            frame_count += 1

            if len(key_frames) >= max_frames:
                break

            # 每 2 秒视频时长汇报一次进度（原为 10 秒）
            progress_interval_frames = max(1, int(fps * 2))
            if frame_count % progress_interval_frames == 0:
                progress = min(frame_count / total_frames, 1.0)
                yield progress, key_frames

        # ---- 降级策略：如果场景切换检测到的帧数太少，用等间隔补充 ----
        if len(key_frames) < min(max_frames, 3):
            # 先用等间隔方式重新提取
            interval_frames = self._extract_by_interval_fallback(
                output_path, max_frames, fps, total_frames, timestamps_found
            )
            for kf in interval_frames:
                if kf.timestamp not in timestamps_found:
                    timestamps_found.add(kf.timestamp)
                    key_frames.append(kf)

        # ---- 如果最终帧数仍少于 max_frames，从已有帧之间等距插入 ----
        if len(key_frames) < max_frames and len(key_frames) > 0:
            self._fill_missing_frames(
                output_path, key_frames, max_frames, fps, total_frames
            )

        # 修正 index
        for i, kf in enumerate(key_frames):
            kf.index = i

        self.vp.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        yield 1.0, key_frames

    def _extract_by_interval_fallback(
        self,
        output_path: Path,
        max_frames: int,
        fps: float,
        total_frames: int,
        existing_timestamps: set,
    ) -> List[KeyFrame]:
        """等间隔采样补充关键帧（降级策略）"""
        result = []
        total_duration = total_frames / fps if fps > 0 else 0
        if total_duration <= 0:
            return result

        needed = max_frames - len(existing_timestamps)
        if needed <= 0:
            return result

        step = total_duration / (needed + 1)
        current_time = step

        while current_time < total_duration:
            timestamp = round(current_time, 2)
            if timestamp not in existing_timestamps:
                frame_idx = int(current_time * fps)
                self.vp.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = self.vp.cap.read()
                if not ret:
                    break

                image_filename = f"keyframe_{timestamp:.2f}s.jpg"
                image_path = output_path / image_filename
                cv2.imwrite(str(image_path), frame)

                result.append(
                    KeyFrame(
                        index=0,
                        timestamp=timestamp,
                        image_path=str(image_path),
                    )
                )
            current_time += step

        return result

    def _fill_missing_frames(
        self,
        output_path: Path,
        key_frames: List[KeyFrame],
        max_frames: int,
        fps: float,
        total_frames: int,
    ):
        """在已有关键帧之间均匀插入额外帧"""
        if len(key_frames) >= max_frames:
            return

        existing_timestamps = {kf.timestamp for kf in key_frames}
        # 按时间排序
        timestamps = sorted(existing_timestamps)
        total_insertions = max_frames - len(timestamps)
        if total_insertions <= 0:
            return

        # 在每对相邻关键帧之间平均分配插入点
        gaps = len(timestamps) - 1
        if gaps <= 0:
            return

        insertions_per_gap = total_insertions // gaps
        remainder = total_insertions % gaps

        new_frames = []
        for g in range(gaps):
            t_start = timestamps[g]
            t_end = timestamps[g + 1]
            n = insertions_per_gap + (1 if g < remainder else 0)
            if n <= 0:
                continue
            step = (t_end - t_start) / (n + 1)
            for i in range(1, n + 1):
                t = round(t_start + step * i, 2)
                if t not in existing_timestamps:
                    existing_timestamps.add(t)
                    frame_idx = int(t * fps)
                    self.vp.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = self.vp.cap.read()
                    if not ret:
                        continue
                    image_filename = f"keyframe_{t:.2f}s.jpg"
                    image_path = output_path / image_filename
                    cv2.imwrite(str(image_path), frame)
                    new_frames.append(
                        KeyFrame(
                            index=0,
                            timestamp=t,
                            image_path=str(image_path),
                        )
                    )

        key_frames.extend(new_frames)
        key_frames.sort(key=lambda x: x.timestamp)

    def extract_by_interval(self, output_dir: str, interval_sec: float = 5.0) -> List[KeyFrame]:
        """
        按固定时间间隔提取关键帧（等间隔采样）

        参数:
            output_dir:    关键帧图片保存目录
            interval_sec:  采样间隔（秒）

        返回:
            List[KeyFrame]: 关键帧列表
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        key_frames = []
        fps = self.vp.get_fps()
        total_frames = self.vp.get_total_frames()
        total_duration = total_frames / fps if fps > 0 else 0

        current_time = 0.0

        while current_time < total_duration:
            frame_idx = int(current_time * fps)
            self.vp.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self.vp.cap.read()

            if not ret:
                break

            timestamp = round(current_time, 2)
            image_filename = f"keyframe_{timestamp:.2f}s.jpg"
            image_path = output_path / image_filename
            cv2.imwrite(str(image_path), frame)

            key_frames.append(
                KeyFrame(
                    index=len(key_frames),
                    timestamp=timestamp,
                    image_path=str(image_path),
                )
            )

            current_time += interval_sec

        self.vp.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return key_frames
