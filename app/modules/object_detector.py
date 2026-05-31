"""
目标检测模块

基于 YOLOv8 实现视频画面中的目标检测与识别，
支持 80 类常见物体（人物、车辆、动物、电子设备等）的实时检测。
"""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Generator, Tuple
from app.models.schemas import DetectedObject
from ultralytics import YOLO
from app.config import settings

from PIL import Image, ImageDraw, ImageFont


def _put_chinese_text(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    font_size: int = 18,
    color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = None,
) -> np.ndarray:
    """在 OpenCV 图像上绘制中文文字（使用 Pillow 渲染）

    OpenCV 的 putText 不支持中文，此函数通过 PIL 绘制后合并回 OpenCV 图像。

    参数:
        img:       OpenCV 图像 (BGR)
        text:      要绘制的文字（支持中文）
        pos:       文字左上角坐标 (x, y)
        font_size: 字号（像素）
        color:     文字颜色 (BGR)
        bg_color:  背景色 (BGR)，None 表示无背景

    返回:
        绘制后的图像副本
    """
    # 转 RGB 供 Pillow 使用
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil, "RGBA")

    # 用无衬线字体渲染中文
    try:
        font = ImageFont.truetype("msyh.ttc", font_size)
    except (IOError, OSError):
        try:
            font = ImageFont.truetype("simsun.ttc", font_size)
        except (IOError, OSError):
            font = ImageFont.load_default()

    # 计算文字尺寸
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    if bg_color:
        # 绘制半透明背景
        overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.rectangle(
            [pos[0], pos[1], pos[0] + tw + 6, pos[1] + th + 6],
            fill=(bg_color[2], bg_color[1], bg_color[0], 160),
        )
        pil = Image.alpha_composite(pil.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(pil)

    # 绘制文字
    draw.text((pos[0] + 3, pos[1] + 3), text, font=font,
              fill=(color[2], color[1], color[0]))

    # 转回 OpenCV BGR
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

# YOLOv8 COCO 80 类中文标签映射
YOLO_LABELS_CN = {
    "person": "人物", "bicycle": "自行车", "car": "汽车", "motorcycle": "摩托车",
    "airplane": "飞机", "bus": "公交车", "train": "火车", "truck": "卡车",
    "boat": "船只", "traffic light": "红绿灯", "fire hydrant": "消防栓",
    "stop sign": "停止标志", "parking meter": "停车计时器", "bench": "长椅",
    "bird": "鸟", "cat": "猫", "dog": "狗", "horse": "马", "sheep": "羊",
    "cow": "牛", "elephant": "大象", "bear": "熊", "zebra": "斑马", "giraffe": "长颈鹿",
    "backpack": "背包", "umbrella": "雨伞", "handbag": "手提包", "tie": "领带",
    "suitcase": "行李箱", "frisbee": "飞盘", "skis": "滑雪板", "snowboard": "滑雪板",
    "sports ball": "运动球", "kite": "风筝", "baseball bat": "棒球棒",
    "baseball glove": "棒球手套", "skateboard": "滑板", "surfboard": "冲浪板",
    "tennis racket": "网球拍", "bottle": "瓶子", "wine glass": "酒杯",
    "cup": "杯子", "fork": "叉子", "knife": "刀", "spoon": "勺子", "bowl": "碗",
    "banana": "香蕉", "apple": "苹果", "sandwich": "三明治", "orange": "橙子",
    "broccoli": "西兰花", "carrot": "胡萝卜", "hot dog": "热狗", "pizza": "披萨",
    "donut": "甜甜圈", "cake": "蛋糕", "chair": "椅子", "couch": "沙发",
    "potted plant": "盆栽", "bed": "床", "dining table": "餐桌",
    "toilet": "马桶", "tv": "电视", "laptop": "笔记本电脑", "mouse": "鼠标",
    "remote": "遥控器", "keyboard": "键盘", "cell phone": "手机",
    "microwave": "微波炉", "oven": "烤箱", "toaster": "烤面包机", "sink": "水槽",
    "refrigerator": "冰箱", "book": "书", "clock": "时钟", "vase": "花瓶",
    "scissors": "剪刀", "teddy bear": "泰迪熊", "hair drier": "吹风机",
    "toothbrush": "牙刷",
}

# 为不同类别分配不同的标注颜色（BGR 格式）
DETECTION_COLORS = {
    "person": (0, 255, 0),        # 绿色
    "car": (255, 0, 0),           # 蓝色
    "truck": (255, 0, 0),         # 蓝色
    "bus": (255, 0, 0),           # 蓝色
    "motorcycle": (0, 0, 255),    # 红色
    "bicycle": (0, 0, 255),       # 红色
    "dog": (0, 255, 255),         # 黄色
    "cat": (0, 255, 255),         # 黄色
    "bird": (0, 255, 255),        # 黄色
    "laptop": (255, 0, 255),      # 紫色
    "cell phone": (255, 0, 255),  # 紫色
    "tv": (255, 0, 255),          # 紫色
    "book": (180, 180, 0),        # 青色
    "chair": (200, 100, 100),     # 棕色系
    "bottle": (100, 200, 200),    # 浅蓝
    "cup": (100, 200, 200),       # 浅蓝
    "dining table": (150, 100, 50), # 深棕色
    "potted plant": (0, 180, 0),  # 深绿
}

def get_chinese_label(label: str) -> str:
    """获取 YOLO 标签对应的中文名称"""
    return YOLO_LABELS_CN.get(label.lower(), label)

def get_detection_color(label: str):
    """根据标签获取固定颜色，未定义则自动生成"""
    if label in DETECTION_COLORS:
        return DETECTION_COLORS[label]
    # 基于标签名哈希生成一致的颜色
    # OpenCV Hue 范围 0-179, Saturation 0-255, Value 0-255
    h = abs(hash(label)) % 180
    return tuple(int(c) for c in cv2.cvtColor(
        np.array([[[h, 200, 200]]], dtype=np.uint8), cv2.COLOR_HSV2BGR
    )[0][0])


class ObjectDetector:
    """目标检测器，封装 YOLOv8 模型"""

    _model = None  # 类级别共享模型实例（单例模式）

    @classmethod
    def get_model(cls):
        """延迟加载 YOLO 模型（首次调用时下载）"""
        if cls._model is None:
            cls._model = YOLO(settings.yolo_model)
        return cls._model

    def detect_frame(self, frame: np.ndarray, conf_threshold: float = 0.5) -> List[dict]:
        """
        检测单帧图像中的目标对象

        参数:
            frame:          图像数据 (numpy array)
            conf_threshold: 置信度阈值（低于此值的结果将被过滤）

        返回:
            List[dict]: 检测结果列表，每项包含 label/confidence/bbox
        """
        model = self.get_model()
        results = model(frame, conf=conf_threshold, verbose=False)

        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                label_idx = int(box.cls[0])
                label = model.names[label_idx]

                detections.append({
                    "label": label,
                    "confidence": round(confidence, 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                })

        return detections

    def detect_on_keyframes(
        self, keyframe_paths: List[str], timestamps: List[float]
    ) -> List[DetectedObject]:
        """
        在多个关键帧上执行目标检测，去重后返回结果

        参数:
            keyframe_paths: 关键帧图片路径列表
            timestamps:     对应的时间戳列表

        返回:
            List[DetectedObject]: 检测到的目标对象列表
        """
        all_detections = []
        seen_objects = set()

        for image_path, timestamp in zip(keyframe_paths, timestamps):
            frame = cv2.imread(image_path)
            if frame is None:
                continue

            detections = self.detect_frame(frame)
            for det in detections:
                # 使用 "标签_置信度" 作为去重键，避免同一目标重复记录
                obj_key = f"{det['label']}_{det['confidence']:.2f}"
                if obj_key not in seen_objects:
                    seen_objects.add(obj_key)
                    all_detections.append(
                        DetectedObject(
                            label=det["label"],
                            confidence=det["confidence"],
                            bbox=det["bbox"],
                            timestamp=timestamp,
                        )
                    )

        return all_detections

    def annotate_frame(self, frame: np.ndarray, detections: List[dict]) -> np.ndarray:
        """
        在图像上绘制检测框和标签（用于可视化）

        参数:
            frame:      原始图像
            detections: 检测结果列表

        返回:
            np.ndarray: 标注后的图像
        """
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            label_en = det["label"]
            label_cn = get_chinese_label(label_en)
            conf = det["confidence"]
            color = get_detection_color(label_en)

            # 绘制检测框
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # 标签文字：中文名 + 置信度
            label_text = f"{label_cn} {conf:.2f}"

            # 用 Pillow 绘制中文标签（带背景色）
            annotated = _put_chinese_text(
                annotated, label_text, (x1, y1 - 22),
                font_size=16, color=(255, 255, 255), bg_color=color,
            )

        return annotated

    def generate_stream_frames(
        self, video_path: str, max_width: int = 854,
        frame_skip: int = 1, conf_threshold: float = 0.4
    ) -> Generator[bytes, None, None]:
        """
        生成 MJPEG 流帧数据（逐帧检测+标注，实时推流）

        对视频逐帧进行目标检测，绘制标注框和中文标签，
        将每一帧编码为 JPEG 图像，以 multipart/x-mixed-replace 格式逐帧输出。

        参数:
            video_path:    视频文件路径
            max_width:     输出画面最大宽度（保持宽高比缩放，提高处理速度）
            frame_skip:    跳帧数（0=每帧处理，1=处理每2帧...）
            conf_threshold: 置信度阈值

        返回:
            Generator[bytes]: 每帧的 MJPEG 分块数据
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 计算等比例缩放
        scale = min(max_width / w, 1.0)
        disp_w, disp_h = int(w * scale), int(h * scale)

        frame_count = 0
        model = self.get_model()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 缩放帧以提高处理速度
            if scale < 1.0:
                disp_frame = cv2.resize(frame, (disp_w, disp_h))
            else:
                disp_frame = frame.copy()

            # 每隔 frame_skip 帧做一次检测，中间帧复用上次结果
            if frame_count % (frame_skip + 1) == 0:
                # 在缩放的帧上检测
                small_for_detect = cv2.resize(disp_frame, (640, int(640 * disp_h / disp_w))) if max(disp_w, disp_h) > 640 else disp_frame
                results = model(small_for_detect, conf=conf_threshold, verbose=False)
                current_detections = []
                for result in results:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        confidence = float(box.conf[0])
                        label_idx = int(box.cls[0])
                        label = model.names[label_idx]

                        # 将检测坐标映射回显示帧尺寸
                        sx = disp_w / small_for_detect.shape[1]
                        sy = disp_h / small_for_detect.shape[0]
                        current_detections.append({
                            "label": label,
                            "confidence": round(confidence, 3),
                            "bbox": [x1 * sx, y1 * sy, x2 * sx, y2 * sy],
                        })
                last_detections = current_detections

            # 绘制标注
            annotated = self.annotate_frame(disp_frame, last_detections if frame_count > 0 else [])

            # 绘制 HUD 信息（当前帧、检测数）
            annotated = _put_chinese_text(
                annotated, f"帧: {frame_count+1}/{total_frames}  检测: {len(last_detections)} 个",
                (10, 8), font_size=16, bg_color=(0, 0, 0),
            )

            # 编码为 JPEG
            ret_jpg, jpg_buf = cv2.imencode(".jpg", annotated, [
                cv2.IMWRITE_JPEG_QUALITY, 80
            ])
            if not ret_jpg:
                frame_count += 1
                continue

            # 生成 MJPEG 分块
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpg_buf)).encode() + b"\r\n"
                b"\r\n" + jpg_buf.tobytes() + b"\r\n"
            )

            frame_count += 1

        cap.release()
