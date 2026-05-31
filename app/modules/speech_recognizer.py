"""
语音识别模块

基于 faster-whisper 实现语音转文字功能，
支持多语言自动检测和分段时间戳输出。
"""
from faster_whisper import WhisperModel
from app.config import settings
from app.models.schemas import TranscriptionResult, TranscriptionSegment


class SpeechRecognizer:
    """语音识别器，封装 faster-whisper 模型"""

    _model = None  # 类级别共享模型实例（单例模式）

    @classmethod
    def get_model(cls):
        """
        获取/初始化 Whisper 模型（延迟加载）
        
        模型仅在首次调用时下载和加载，后续复用。
        根据配置自动选择 int8（CPU）或 float16（GPU）精度。
        """
        if cls._model is None:
            compute_type = "int8" if settings.effective_device == "cpu" else "float16"
            cls._model = WhisperModel(
                settings.whisper_model,
                device=settings.effective_device,
                compute_type=compute_type,
            )
        return cls._model

    def transcribe(self, audio_path: str, language: str = None) -> TranscriptionResult:
        """
        对音频文件执行语音识别

        参数:
            audio_path: 音频文件路径
            language:   指定语言代码（如 "zh"、"en"），None 为自动检测

        返回:
            TranscriptionResult: 包含分段文本、完整文本和语言信息
        """
        model = self.get_model()

        # 执行语音识别
        segments, info = model.transcribe(
            audio_path,
            beam_size=5,
            best_of=5,
            language=language,
        )

        # 将 faster-whisper 的分段结果转换为统一数据模型
        transcription_segments = []
        full_text_parts = []

        for seg in segments:
            transcription_segments.append(
                TranscriptionSegment(
                    start=round(seg.start, 2),
                    end=round(seg.end, 2),
                    text=seg.text.strip(),
                    confidence=round(seg.avg_logprob, 3) if hasattr(seg, 'avg_logprob') else None,
                )
            )
            full_text_parts.append(seg.text.strip())

        return TranscriptionResult(
            language=info.language if info else "unknown",
            segments=transcription_segments,
            full_text=" ".join(full_text_parts),
        )
