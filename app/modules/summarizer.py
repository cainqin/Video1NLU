"""
内容摘要模块

基于 LLM（大语言模型）融合多模态信息生成视频内容摘要。
支持 OpenAI API 和本地 Ollama 两种模式，
当无 LLM 配置时使用规则回退方案。
"""
import json
from typing import Optional, Any
from app.config import settings
from app.models.schemas import (
    VideoInfo,
    TranscriptionResult,
    VideoSummary,
    SceneDescription,
    DetectedObject,
)


class ContentSummarizer:
    """内容摘要生成器，利用 LLM 综合多模态信息生成结构化摘要"""

    def __init__(self):
        self.provider = settings.llm_provider

    @staticmethod
    def _normalize_string_list(items: Any) -> list[str]:
        """将 LLM 返回的值统一为字符串列表

        LLM 有时返回纯字符串列表 ["a", "b"]，
        有时返回字典列表 [{"quote": "a", ...}, {"quote": "b", ...}]。
        此函数统一提取第一个文本值作为字符串。
        """
        if not isinstance(items, list):
            return []
        result = []
        for item in items:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                # 取字典中第一个有意义的文本值
                text_keys = ["quote", "text", "content", "item", "entity", "name", "title"]
                for k in text_keys:
                    v = item.get(k)
                    if v and isinstance(v, str):
                        result.append(v)
                        break
                else:
                    # 如果都没匹配到，取第一个字符串值
                    for v in item.values():
                        if v and isinstance(v, str):
                            result.append(v)
                            break
        return result

    def _call_llm(self, prompt: str) -> Optional[str]:
        """根据配置选择 LLM 调用方式"""
        if self.provider == "openai" and settings.llm_api_key:
            return self._call_openai(prompt)
        elif self.provider == "ollama":
            return self._call_ollama(prompt)
        else:
            return self._local_fallback(prompt)

    def _call_openai(self, prompt: str) -> Optional[str]:
        """
        调用 OpenAI 兼容 API
        
        支持 OpenAI、Azure OpenAI、以及任何兼容的 API 服务。
        """
        import httpx

        headers = {
            "Authorization": f"Bearer {settings.llm_api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a professional video content analyst. "
                    "Extract and summarize key information from video content. "
                    "Always respond in Chinese (Simplified).",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
            "max_tokens": 2000,
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    f"{settings.llm_api_base}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                result = response.json()
                return result["choices"][0]["message"]["content"]
        except Exception as e:
            return f"LLM call failed: {str(e)}"

    def _call_ollama(self, prompt: str) -> Optional[str]:
        """
        调用本地 Ollama 服务

        需要在本地运行 Ollama 并加载对应模型。
        """
        import httpx

        payload = {
            "model": settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3},
        }

        try:
            with httpx.Client(timeout=120.0) as client:
                response = client.post(
                    f"{settings.ollama_base_url}/api/generate",
                    json=payload,
                )
                response.raise_for_status()
                result = response.json()
                return result.get("response", "")
        except Exception as e:
            return f"Ollama call failed: {str(e)}"

    def _local_fallback(self, prompt: str) -> str:
        """当未配置任何 LLM 时的降级提示"""
        return (
            "LLM API not configured. Please set LLM_API_KEY in .env file "
            "or configure Ollama for AI-powered summarization. "
            "Basic information extraction was completed without LLM enhancement."
        )

    def summarize(
        self,
        video_info: VideoInfo,
        transcription: Optional[TranscriptionResult] = None,
        scene_descriptions: Optional[list] = None,
        objects_detected: Optional[list] = None,
    ) -> VideoSummary:
        """
        综合视频信息生成结构化内容摘要

        融合语音转录文本、场景描述和目标检测结果，
        通过 LLM 提取关键话题、重要引用和主要实体。

        参数:
            video_info:        视频基本信息
            transcription:     语音识别结果
            scene_descriptions: 场景描述列表
            objects_detected:  检测到的目标对象列表

        返回:
            VideoSummary: 结构化视频摘要
        """
        transcript_text = transcription.full_text if transcription else "未检测到语音内容"

        # 整理场景描述文本
        scene_text = ""
        if scene_descriptions:
            for sd in scene_descriptions:
                scene_text += f"- 在 {sd.timestamp}秒: {sd.description}\n"

        # 整理检测到的目标
        object_text = ""
        if objects_detected:
            unique_objects = set(obj.label for obj in objects_detected)
            object_text = ", ".join(sorted(unique_objects))

        # 语言提示（强制中文回复）
        language_hint = "请务必使用简体中文进行分析和回复。"
        if transcription:
            language_hint += f" 视频原始语言是: {transcription.language}。"

        prompt = f"""分析以下视频内容并提供全面摘要。

视频信息:
- 时长: {video_info.duration} 秒
- 分辨率: {video_info.width}x{video_info.height}
{language_hint}

语音转录文本:
{transcript_text[:8000]}

视觉场景描述:
{scene_text}

检测到的对象:
{object_text}

请提供结构化分析，包含以下部分:
1. overall_description: 视频内容的总体摘要（2-3句话）
2. key_topics: 讨论或展示的 3-5 个主要话题（纯字符串列表）
3. important_quotes: 转录文本中的 2-3 条关键引用（纯字符串列表，每条仅包含引用文字）
4. action_items: 行动项或关键要点（纯字符串列表）
5. main_entities: 主要人物、地点或事物（纯字符串列表）

请以 JSON 格式返回，使用这些确切的键名。
重要: important_quotes 必须是纯字符串列表，不要使用字典对象。"""

        response = self._call_llm(prompt)

        # 尝试解析 LLM 返回的 JSON 结果
        try:
            if response:
                cleaned = response.strip()
                # 处理 markdown 代码块包裹的情况
                if cleaned.startswith("```json"):
                    cleaned = cleaned[7:]
                if cleaned.startswith("```"):
                    cleaned = cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                cleaned = cleaned.strip()

                data = json.loads(cleaned)
                return VideoSummary(
                    title=data.get("title", f"视频分析 - {video_info.filename}"),
                    duration_info=f"{video_info.duration}秒",
                    overall_description=data.get("overall_description", ""),
                    key_topics=self._normalize_string_list(data.get("key_topics", [])),
                    important_quotes=self._normalize_string_list(data.get("important_quotes", [])),
                    action_items=self._normalize_string_list(data.get("action_items", [])),
                    main_entities=self._normalize_string_list(data.get("main_entities", [])),
                )
        except (json.JSONDecodeError, KeyError):
            pass

        # JSON 解析失败时使用规则回退方案
        return self._create_basic_summary(video_info, transcription, scene_descriptions, objects_detected)

    def _create_basic_summary(
        self,
        video_info: VideoInfo,
        transcription: Optional[TranscriptionResult],
        scene_descriptions: Optional[list],
        objects_detected: Optional[list],
    ) -> VideoSummary:
        """
        基于规则的基础摘要生成（无 LLM 时的降级方案）

        从场景描述、转录文本和目标检测结果中
        提取基本信息构造结构化摘要。
        """
        key_topics = []
        if scene_descriptions:
            seen = set()
            for sd in scene_descriptions:
                if sd.description not in seen:
                    seen.add(sd.description)
                    key_topics.append(sd.description)

        important_quotes = []
        if transcription and transcription.segments:
            for seg in transcription.segments[:3]:
                important_quotes.append(seg.text)

        entities = []
        if objects_detected:
            entities = list(set(obj.label for obj in objects_detected))[:10]

        return VideoSummary(
            title=f"视频分析 - {video_info.filename}",
            duration_info=f"{video_info.duration} 秒",
            overall_description=f"该视频时长 {video_info.duration} 秒，"
            f"{'包含' if video_info.has_audio else '不包含'}音频内容。",
            key_topics=key_topics[:5],
            important_quotes=important_quotes,
            action_items=[],
            main_entities=entities,
        )
