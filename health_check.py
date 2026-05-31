"""
Video1NLU 健康自检脚本

用于验证：
1. 所有 API 端点是否正常工作
2. 数据模型能否正确序列化/反序列化
"""
import json
import httpx
import sys

# ========== 第一部分：API 端点测试 ==========
BASE_URL = "http://localhost:8000"

# 待测试的端点列表（名称, 请求函数）
ENDPOINTS = [
    ("GET /api/v1/health", lambda: httpx.get(f"{BASE_URL}/api/v1/health")),
    ("GET / (redirect)", lambda: httpx.get(f"{BASE_URL}/", follow_redirects=False)),
    ("GET /docs", lambda: httpx.get(f"{BASE_URL}/docs")),
    ("GET /openapi.json", lambda: httpx.get(f"{BASE_URL}/openapi.json")),
    ("GET /api/v1/analyze/bad-id (预期404)", lambda: httpx.get(f"{BASE_URL}/api/v1/analyze/bad-id")),
    ("GET /api/v1/analyze/bad-id/status (预期404)", lambda: httpx.get(f"{BASE_URL}/api/v1/analyze/bad-id/status")),
    ("DELETE /api/v1/analyze/bad-id (预期404)", lambda: httpx.delete(f"{BASE_URL}/api/v1/analyze/bad-id")),
    ("GET /api/v1/analyze/bad-id/frames/0 (预期404)", lambda: httpx.get(f"{BASE_URL}/api/v1/analyze/bad-id/frames/0")),
]

print("=" * 60)
print("  Video1NLU - API 端点自检")
print("=" * 60)

api_ok = True
for name, req_fn in ENDPOINTS:
    try:
        response = req_fn()
        # 判断结果是否符合预期
        if response.status_code < 500:
            icon = "通过"
            if response.status_code >= 400 and "预期404" in name:
                icon = "通过（预期404）"
            elif response.status_code >= 400:
                icon = "警告"
                api_ok = False
        else:
            icon = "失败"
            api_ok = False
        print(f"  [{icon}] {name}")
        print(f"         -> 状态码 {response.status_code}")
    except Exception as e:
        print(f"  [错误] {name}")
        print(f"         -> {type(e).__name__}: {e}")
        api_ok = False

# 检查 OpenAPI 注册的路由
try:
    openapi = httpx.get(f"{BASE_URL}/openapi.json").json()
    paths = openapi.get("paths", {})
    print(f"\n  已注册路由 ({len(paths)} 条):")
    for path in sorted(paths):
        methods = list(openapi["paths"][path].keys())
        print(f"    {', '.join(m.upper() for m in methods):<12} {path}")
except Exception as e:
    print(f"\n  [错误] 获取 OpenAPI 规范失败: {e}")
    api_ok = False

print("=" * 60)
print(f"  API 结果: {'全部通过' if api_ok else '存在异常'}")
print("=" * 60)


# ========== 第二部分：数据模型序列化测试 ==========
print("\n\n")
print("=" * 60)
print("  数据模型序列化自检")
print("=" * 60)

from app.models.schemas import (
    AnalysisResult, AnalysisStatus, VideoInfo,
    TranscriptionResult, TranscriptionSegment, KeyFrame, DetectedObject,
    SceneDescription, VideoSummary,
)

model_ok = True

# 测试1：空 AnalysisResult 序列化
r1 = AnalysisResult(task_id="test-1", status=AnalysisStatus.PENDING)
d1 = r1.model_dump()
assert d1["status"] == "pending"
assert d1["progress"] == 0.0
assert d1["key_frames"] == []
print("  [通过] 空 AnalysisResult 序列化")

# 测试2：完整 AnalysisResult 序列化为 JSON
r2 = AnalysisResult(
    task_id="test-2",
    status=AnalysisStatus.COMPLETED,
    progress=1.0,
    video_info=VideoInfo(
        filename="test.mp4", duration=120.5, width=1920, height=1080,
        fps=30.0, total_frames=3615, has_audio=True,
    ),
    transcription=TranscriptionResult(
        language="zh",
        segments=[TranscriptionSegment(start=0.0, end=5.0, text="你好世界")],
        full_text="你好世界",
    ),
    key_frames=[KeyFrame(index=0, timestamp=5.0, image_path="/tmp/frame.jpg")],
    objects_detected=[DetectedObject(label="person", confidence=0.95, bbox=[10, 20, 100, 200], timestamp=5.0)],
    scene_descriptions=[SceneDescription(timestamp=5.0, description="a person", objects=[])],
    summary=VideoSummary(
        title="摘要", duration_info="120s", overall_description="测试",
        key_topics=["AI"], important_quotes=[], action_items=[], main_entities=[],
    ),
)
json_str = json.dumps(r2.model_dump(), ensure_ascii=False, default=str)
assert len(json_str) > 100
print(f"  [通过] 完整 AnalysisResult -> JSON ({len(json_str)} 字符)")

# 测试3：model_dump(mode='json')
d3 = r2.model_dump(mode="json")
assert isinstance(d3["status"], str)
print(f"  [通过] model_dump(mode='json') - status 类型: {type(d3['status']).__name__}")

# 测试4：JSON 回环（序列化后反序列化）
r3 = AnalysisResult(**d3)
assert r3.task_id == "test-2"
print("  [通过] JSON 回环 (AnalysisResult(**dict))")

print("=" * 60)
print(f"  模型结果: 全部通过")
print("=" * 60)

sys.exit(0 if api_ok and model_ok else 1)
