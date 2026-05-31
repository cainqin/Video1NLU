"""
视觉场景分析模块

基于 CLIP（Contrastive Language-Image Pre-training）模型
实现零样本场景理解，通过对比图文相似度识别画面场景类型。
"""
import cv2
import numpy as np
from PIL import Image
from typing import List, Optional
from app.models.schemas import SceneDescription, DetectedObject
from app.config import settings


class VisualAnalyzer:
    """视觉分析器，使用 CLIP 模型进行零样本场景分类"""

    _processor = None  # CLIP 图像处理器
    _model = None      # CLIP 模型实例

    @classmethod
    def _load_models(cls):
        """延迟加载 CLIP 模型和处理器"""
        if cls._processor is None or cls._model is None:
            from transformers import CLIPProcessor, CLIPModel
            model_name = "openai/clip-vit-base-patch32"
            cls._model = CLIPModel.from_pretrained(model_name)
            cls._processor = CLIPProcessor.from_pretrained(model_name)
            if settings.effective_device == "cuda":
                cls._model = cls._model.to("cuda")
        return cls._processor, cls._model

    @classmethod
    def _get_scene_mapping(cls) -> dict:
        """获取场景模板与中文描述的映射"""
        return {
            "a scene indoors": "室内场景",
            "a scene outdoors": "室外场景",
            "a person speaking": "人物演讲/发言",
            "multiple people talking": "多人交谈/讨论",
            "a presentation or slideshow": "演示文稿/幻灯片",
            "a computer screen": "电脑屏幕/软件界面",
            "a natural landscape": "自然风景/户外风光",
            "a city street": "城市街道/建筑",
            "a classroom or lecture hall": "教室/演讲厅",
            "a meeting room": "会议室/办公环境",
            "a close-up of a person's face": "人物面部特写",
            "text and documents": "文字/文档/书籍",
            "a technological device": "科技产品/电子设备",
            "food and dining": "食物/餐饮场景",
            "a sports or action scene": "运动/动作/竞技",
            "an animal": "动物/宠物",
            "a vehicle": "车辆/交通工具",
            "a building or architecture": "建筑/土木工程",
            "a sunset or sunrise": "日出/日落/霞光",
            "a night scene": "夜景/灯光",
            "a quiet and peaceful scene": "安静平和的画面",
            "a busy and crowded scene": "繁忙拥挤的场景",
            "a classroom teaching scene": "课堂教学/授课",
            "a demonstration or tutorial": "操作演示/教程",
        }

    @classmethod
    def _get_scene_templates(cls) -> List[str]:
        """获取预设的场景候选标签列表（英文，供模型识别）"""
        return list(cls._get_scene_mapping().keys())

    def describe_scene(self, image: np.ndarray) -> str:
        """
        对单张图片进行场景描述
        
        通过 CLIP 计算图片与预设场景标签的相似度，
        返回最匹配的中文场景描述。

        参数:
            image: 图像数据 (numpy array, BGR 格式)

        返回:
            str: 中文场景描述文本
        """
        processor, model = self._load_models()

        # 转换为 RGB 格式的 PIL 图像
        image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        mapping = self._get_scene_mapping()
        templates = list(mapping.keys())

        # 计算图文相似度
        inputs = processor(
            text=templates,
            images=image_pil,
            return_tensors="pt",
            padding=True,
        )

        if settings.effective_device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        outputs = model(**inputs)
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1).detach().cpu().numpy()[0]

        # 获取概率最高的索引
        best_idx = probs.argmax()
        best_template = templates[best_idx]
        
        # 返回对应的中文描述
        return mapping.get(best_template, best_template)

    def analyze_keyframes(
        self,
        keyframe_paths: List[str],
        timestamps: List[float],
        existing_objects: Optional[List[DetectedObject]] = None,
    ) -> List[SceneDescription]:
        """
        对多个关键帧进行场景分析

        每个关键帧会得到场景描述，并关联附近检测到的目标对象。

        参数:
            keyframe_paths:  关键帧图片路径列表
            timestamps:      对应的时间戳列表
            existing_objects: 已检测到的目标对象列表（用于关联）

        返回:
            List[SceneDescription]: 场景描述列表
        """
        scenes = []

        for img_path, ts in zip(keyframe_paths, timestamps):
            image = cv2.imread(img_path)
            if image is None:
                continue

            description = self.describe_scene(image)

            # 关联该时间点附近检测到的目标对象
            frame_objects = []
            if existing_objects:
                frame_objects = [
                    obj for obj in existing_objects
                    if abs(obj.timestamp - ts) < 2.0
                ]

            scenes.append(
                SceneDescription(
                    timestamp=ts,
                    description=description,
                    objects=frame_objects,
                )
            )

        return scenes
