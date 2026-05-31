/**
 * Video1NLU - 前端交互逻辑
 *
 * 功能：文件上传、分析启动、详细进度轮询（阶段/帧数/百分比）、
 *       结果展示、关键帧标注切换预览
 */

// ============ DOM 引用 ============
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const selectBtn = document.getElementById('selectBtn');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const fileSize = document.getElementById('fileSize');
const changeFileBtn = document.getElementById('changeFileBtn');
const analyzeBtn = document.getElementById('analyzeBtn');

// 详细进度面板
const progressCard = document.getElementById('progressCard');
const progressFill = document.getElementById('progressFill');
const progressStage = document.getElementById('progressStage');
const progressPct = document.getElementById('progressPct');
const progressDetail = document.getElementById('progressDetail');
const stageIndicator = document.getElementById('stageIndicator');
const frameInfo = document.getElementById('frameInfo');
const frameInfoText = document.getElementById('frameInfoText');

// 结果区域
const resultSection = document.getElementById('resultSection');
const statusBadge = document.getElementById('statusBadge');
const annotateBar = document.getElementById('annotateBar');
const annotateToggle = document.getElementById('annotateToggle');
const keyframesGrid = document.getElementById('keyframesGrid');

// 实时预览
const previewImg = document.getElementById('previewImg');
const previewPlaceholder = document.getElementById('previewPlaceholder');
const previewStartBtn = document.getElementById('previewStartBtn');
const previewStopBtn = document.getElementById('previewStopBtn');
const previewFrameSkip = document.getElementById('previewFrameSkip');
const previewQuality = document.getElementById('previewQuality');
const previewStatusDot = document.getElementById('previewStatusDot');
const previewStatusText = document.getElementById('previewStatusText');
const previewPlayer = document.getElementById('previewPlayer');

// 选项
const optTranscription = document.getElementById('optTranscription');
const optKeyframes = document.getElementById('optKeyframes');
const optObjectDetection = document.getElementById('optObjectDetection');
const optSceneDescription = document.getElementById('optSceneDescription');
const optSummary = document.getElementById('optSummary');
const maxKeyframes = document.getElementById('maxKeyframes');

// ============ 状态 ============
let selectedFile = null;
let currentTaskId = null;
let pollTimer = null;
let showAnnotated = true;
let previewStreamUrl = null;

// ============ 阶段名称索引映射 ============
const STAGE_KEYWORDS = {
    '初始化': 0,
    '读取视频信息': 1,
    '语音转文字': 2,
    '提取关键帧': 3,
    '目标检测': 4,
    '场景分析': 5,
    '生成摘要': 6,
    '完成': 7,
};

// ============ 文件选择逻辑 ============

selectBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
});

dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const files = e.dataTransfer.files;
    if (files.length > 0) handleFileSelect(files[0]);
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) handleFileSelect(e.target.files[0]);
});

changeFileBtn.addEventListener('click', () => {
    resetUpload();
});

function handleFileSelect(file) {
    const allowed = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();

    if (!allowed.includes(ext)) {
        alert('不支持的文件格式，请选择 mp4/avi/mov/mkv/webm/flv/wmv');
        return;
    }

    if (file.size > 500 * 1024 * 1024) {
        alert('文件过大，最大允许 500MB');
        return;
    }

    selectedFile = file;
    dropZone.hidden = true;
    fileInfo.hidden = false;
    fileName.textContent = file.name;
    fileSize.textContent = formatSize(file.size);
    analyzeBtn.disabled = false;
    clearResults();
    statusBadge.textContent = '等待分析';
    statusBadge.className = 'status-badge waiting';
}

function resetUpload() {
    selectedFile = null;
    if (currentTaskId) stopPolling();
    stopPreview();
    dropZone.hidden = false;
    fileInfo.hidden = true;
    analyzeBtn.disabled = true;
    progressCard.hidden = true;
    // resultSection.hidden = true; // 保持结果区可见
    annotateBar.hidden = true;
    currentTaskId = null;
    fileInput.value = '';
    resetStageIndicator();

    // 重置结果区状态
    statusBadge.textContent = '等待分析';
    statusBadge.className = 'status-badge waiting';
    clearResults();
}

function formatSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

// ============ 阶段指示器 ============

function resetStageIndicator() {
    document.querySelectorAll('.stage-step').forEach(el => {
        el.classList.remove('active', 'done');
    });
}

function updateStageIndicator(stageName) {
    const idx = STAGE_KEYWORDS[stageName];
    if (idx === undefined) return;

    document.querySelectorAll('.stage-step').forEach(el => {
        const stageIdx = parseInt(el.dataset.stage);
        el.classList.remove('active');

        if (stageIdx < idx) {
            el.classList.add('done');
            el.classList.remove('active');
        } else if (stageIdx === idx) {
            el.classList.add('active');
            el.classList.remove('done');
        } else {
            el.classList.remove('done', 'active');
        }
    });
}

// ============ 分析逻辑 ============

analyzeBtn.addEventListener('click', startAnalysis);

async function startAnalysis() {
    if (!selectedFile) return;

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = '正在上传...';
    progressCard.hidden = false;
    progressFill.style.width = '3%';
    progressStage.textContent = '上传中';
    progressPct.textContent = '3%';
    progressDetail.textContent = '正在上传视频文件...';
    frameInfo.hidden = true;
    resetStageIndicator();

    // 更新结果区状态
    statusBadge.textContent = '处理中';
    statusBadge.className = 'status-badge processing';
    clearResults();

    try {
        const form = new FormData();
        form.append('file', selectedFile);
        form.append('enable_transcription', optTranscription.checked);
        form.append('enable_keyframes', optKeyframes.checked);
        form.append('enable_object_detection', optObjectDetection.checked);
        form.append('enable_scene_description', optSceneDescription.checked);
        form.append('enable_summary', optSummary.checked);
        form.append('max_keyframes', maxKeyframes.value);

        const response = await fetch('/api/v1/analyze', {
            method: 'POST',
            body: form,
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || '上传失败');
        }

        const data = await response.json();
        currentTaskId = data.task_id;

        progressFill.style.width = '8%';
        progressStage.textContent = '排队中';
        progressPct.textContent = '8%';
        progressDetail.textContent = '任务已提交，等待分析...';
        analyzeBtn.textContent = '分析中...';

        startPolling(currentTaskId);

    } catch (err) {
        progressStage.textContent = '上传失败';
        progressPct.textContent = '—';
        progressDetail.textContent = err.message;
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = '重新分析';
    }
}

// ============ 轮询结果 ============

function startPolling(taskId) {
    stopPolling();
    pollTimer = setInterval(() => pollResult(taskId), 1500);
}

function stopPolling() {
    if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
    }
}

/**
 * 从后端返回的 progress_stage 字符串推算阶段索引
 */
function getStageIndex(stageName) {
    return STAGE_KEYWORDS[stageName] !== undefined ? STAGE_KEYWORDS[stageName] : -1;
}

async function pollResult(taskId) {
    try {
        const response = await fetch(`/api/v1/analyze/${taskId}`);
        if (!response.ok) {
            if (response.status === 404) {
                stopPolling();
                progressStage.textContent = '任务已丢失';
                progressPct.textContent = '—';
                progressDetail.textContent = '';
                return;
            }
            return;
        }

        const result = await response.json();

        // ---- 更新详细进度 ----
        updateDetailedProgress(result);

        // ---- 完成/失败处理 ----
        if (result.status === 'completed') {
            stopPolling();
            analyzeBtn.textContent = '分析完成';
            displayResults(result);
        } else if (result.status === 'failed') {
            stopPolling();
            progressStage.textContent = '分析失败';
            progressPct.textContent = '失败';
            progressDetail.textContent = result.error || '未知错误';
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = '重新分析';
            statusBadge.textContent = '失败';
            statusBadge.className = 'status-badge failed';
            // resultSection.hidden = false; // 已经默认可见
        }

    } catch (err) {
        console.error('Poll error:', err);
    }
}

/**
 * 更新详细进度面板（进度条、阶段名、百分比、详情、阶段指示器、当前帧）
 */
function updateDetailedProgress(result) {
    const pct = Math.round((result.progress || 0) * 100);

    // 进度条
    progressFill.style.width = Math.max(pct, 2) + '%';

    // 阶段名称 + 百分比
    progressStage.textContent = result.progress_stage || '处理中';
    progressPct.textContent = pct + '%';

    // 详情信息
    progressDetail.textContent = result.progress_message || '';

    // 阶段指示器
    if (result.progress_stage) {
        updateStageIndicator(result.progress_stage);
    }

    // 帧信息（目标检测阶段才显示）
    if (result.progress_stage === '目标检测' && result.total_frames > 0) {
        frameInfo.hidden = false;
        frameInfoText.textContent = `处理帧 ${result.current_frame || 0} / ${result.total_frames}`;
    } else if (result.progress_stage === '提取关键帧' && result.total_frames > 0) {
        frameInfo.hidden = false;
        frameInfoText.textContent = `扫描帧中... 共 ${result.total_frames} 帧`;
    } else {
        frameInfo.hidden = true;
    }
}

// ============ 结果展示 ============

function displayResults(result) {
    // resultSection.hidden = false; // 已经默认可见

    statusBadge.textContent = '已完成';
    statusBadge.className = 'status-badge completed';

    // 显示标注切换栏（只有启用目标检测且有标注帧时才显示）
    const hasAnnotated = result.objects_detected && result.objects_detected.length > 0;
    annotateBar.hidden = !hasAnnotated;

    displayInfo(result.video_info);
    displayTranscription(result.transcription);
    displayKeyframes(result.key_frames);
    displayObjects(result.objects_detected);
    displayScenes(result.scene_descriptions);
    displaySummary(result.summary);

    progressFill.style.width = '100%';
    progressStage.textContent = '完成';
    progressPct.textContent = '100%';
    progressDetail.textContent = '分析完成！';
}

function clearResults() {
    document.getElementById('infoGrid').innerHTML = '';
    document.getElementById('transcriptionContent').innerHTML = '<p class="placeholder-text">暂无语音识别结果</p>';
    document.getElementById('keyframesGrid').innerHTML = '<p class="placeholder-text">暂无关键帧</p>';
    document.getElementById('objectsList').innerHTML = '<p class="placeholder-text">暂无目标检测结果</p>';
    document.getElementById('scenesList').innerHTML = '<p class="placeholder-text">暂无场景分析结果</p>';
    document.getElementById('summaryContent').innerHTML = '<p class="placeholder-text">暂无内容摘要</p>';
    
    // 重置预览图
    previewImg.src = '';
    previewPlaceholder.hidden = false;
}

function displayInfo(info) {
    if (!info) return;
    const grid = document.getElementById('infoGrid');
    const items = [
        { label: '文件名', value: info.filename },
        { label: '时长', value: info.duration + ' 秒' },
        { label: '分辨率', value: info.width + ' x ' + info.height },
        { label: '帧率', value: info.fps + ' fps' },
        { label: '总帧数', value: info.total_frames.toLocaleString() },
        { label: '音频', value: info.has_audio ? '有' : '无' },
    ];
    grid.innerHTML = items.map(item => `
        <div class="info-item">
            <div class="label">${item.label}</div>
            <div class="value">${item.value}</div>
        </div>
    `).join('');
}

function displayTranscription(trans) {
    const container = document.getElementById('transcriptionContent');
    if (!trans || !trans.segments || trans.segments.length === 0) {
        container.innerHTML = '<p class="placeholder-text">视频中未检测到语音内容，或语音识别未启用</p>';
        return;
    }

    const langMap = { zh: '中文', en: '英语', ja: '日语', ko: '韩语', unknown: '未知' };
    let html = `<p style="font-size:12px;color:#667085;margin-bottom:12px">语言: ${langMap[trans.language] || trans.language} | 共 ${trans.segments.length} 段</p>`;
    html += trans.segments.map(seg => `
        <div class="transcript-segment">
            <div class="segment-time">${formatTime(seg.start)} \u2192 ${formatTime(seg.end)}</div>
            <div class="segment-text">${escapeHtml(seg.text)}</div>
        </div>
    `).join('');
    container.innerHTML = html;
}

/**
 * 渲染关键帧（支持原图和标注图切换）
 */
function displayKeyframes(frames) {
    if (!frames || frames.length === 0) {
        keyframesGrid.innerHTML = '<p class="placeholder-text">未提取到关键帧</p>';
        return;
    }

    renderKeyframes(frames, showAnnotated);
}

function renderKeyframes(frames, useAnnotated) {
    const hasAnnotated = !annotateBar.hidden && useAnnotated;

    keyframesGrid.innerHTML = frames.map(kf => {
        const imgSrc = hasAnnotated
            ? `/api/v1/analyze/${currentTaskId}/frames/${kf.index}/annotated`
            : `/api/v1/analyze/${currentTaskId}/frames/${kf.index}`;

        return `
            <div class="keyframe-card">
                <div class="img-wrapper">
                    <img src="${imgSrc}"
                         alt="关键帧 ${formatTime(kf.timestamp)}"
                         loading="lazy"
                         onerror="this.src='/api/v1/analyze/${currentTaskId}/frames/${kf.index}'">
                    ${hasAnnotated ? '<span class="annotate-badge">\u25A3 标注</span>' : ''}
                </div>
                <div class="caption">${formatTime(kf.timestamp)}${kf.description ? ' - ' + escapeHtml(kf.description) : ''}</div>
            </div>
        `;
    }).join('');
}

// 标注切换事件
annotateToggle.addEventListener('change', () => {
    showAnnotated = annotateToggle.checked;

    // 从 AnalysisResult 获取 key_frames 重新渲染
    if (currentTaskId) {
        // 从已存在的 DOM 信息重新获取——更简单：直接刷新当前帧显示
        const frames = window._lastKeyframes || [];
        if (frames.length > 0) {
            renderKeyframes(frames, showAnnotated);
        }
    }
});

function displayObjects(objects) {
    const container = document.getElementById('objectsList');
    if (!objects || objects.length === 0) {
        container.innerHTML = '<p class="placeholder-text">未检测到目标对象</p>';
        return;
    }

    const groups = {};
    objects.forEach(obj => {
        if (!groups[obj.label]) groups[obj.label] = [];
        groups[obj.label].push(obj);
    });

    container.innerHTML = Object.entries(groups).map(([label, items]) => `
        <div style="margin-bottom:12px">
            <div style="font-size:14px;font-weight:500;color:#1a1a2e;margin-bottom:4px">
                ${cnLabel(label)}
                <span style="font-weight:400;color:#98a2b3;font-size:12px">\u00D7 ${items.length}</span>
            </div>
            <div>
                ${items.map(obj => `
                    <span class="object-tag">
                        ${cnLabel(obj.label)} ${obj.confidence.toFixed(2)}
                        <span class="conf">@${formatTime(obj.timestamp)}</span>
                    </span>
                `).join('')}
            </div>
        </div>
    `).join('');
}

function displayScenes(scenes) {
    const container = document.getElementById('scenesList');
    if (!scenes || scenes.length === 0) {
        container.innerHTML = '<p class="placeholder-text">未生成场景描述</p>';
        return;
    }

    container.innerHTML = scenes.map(s => `
        <div class="scene-item">
            <span class="scene-time">${formatTime(s.timestamp)}</span>
            <span class="scene-desc">${escapeHtml(s.description)}</span>
        </div>
    `).join('');
}

function displaySummary(summary) {
    const container = document.getElementById('summaryContent');
    if (!summary) {
        container.innerHTML = '<p class="placeholder-text">未生成摘要（需配置 LLM 或启用摘要功能）</p>';
        return;
    }

    let html = '';

    if (summary.overall_description) {
        html += `
            <div class="summary-section">
                <h3>总体描述</h3>
                <p class="summary-text">${escapeHtml(summary.overall_description)}</p>
            </div>
        `;
    }

    if (summary.key_topics && summary.key_topics.length > 0) {
        html += `
            <div class="summary-section">
                <h3>关键话题</h3>
                <div>${summary.key_topics.map(t => `<span class="topic-tag">${escapeHtml(t)}</span>`).join('')}</div>
            </div>
        `;
    }

    if (summary.important_quotes && summary.important_quotes.length > 0) {
        html += `
            <div class="summary-section">
                <h3>重要引用</h3>
                ${summary.important_quotes.map(q => `<div class="quote-block">${escapeHtml(q)}</div>`).join('')}
            </div>
        `;
    }

    if (summary.action_items && summary.action_items.length > 0) {
        html += `
            <div class="summary-section">
                <h3>行动要点</h3>
                <ul style="padding-left:20px;font-size:14px;color:#344054">
                    ${summary.action_items.map(a => `<li style="margin-bottom:4px">${escapeHtml(a)}</li>`).join('')}
                </ul>
            </div>
        `;
    }

    if (summary.main_entities && summary.main_entities.length > 0) {
        html += `
            <div class="summary-section">
                <h3>主要实体</h3>
                <div>${summary.main_entities.map(e => `<span class="topic-tag">${escapeHtml(e)}</span>`).join('')}</div>
            </div>
        `;
    }

    container.innerHTML = html || '<p class="placeholder-text">摘要内容为空</p>';
}

// 重写 displayKeyframes 以保存引用（供标注切换使用）
const _origDisplayKeyframes = displayKeyframes;
displayKeyframes = function(frames) {
    window._lastKeyframes = frames;
    _origDisplayKeyframes(frames);
};

// ============ 实时预览控制 ============

function stopPreview() {
    if (previewImg.src) {
        previewImg.src = '';
    }
    previewImg.hidden = true;
    previewPlaceholder.hidden = false;
    previewStartBtn.disabled = false;
    previewStartBtn.textContent = '开始预览';
    previewStopBtn.disabled = true;
    previewStatusDot.className = 'preview-status-dot';
    previewStatusText.textContent = '已停止';
    previewStreamUrl = null;
}

function startPreview() {
    if (!currentTaskId) return;

    const frameSkip = previewFrameSkip.value;
    const maxWidth = previewQuality.value;

    previewStreamUrl = `/api/v1/analyze/${currentTaskId}/preview?max_width=${maxWidth}&frame_skip=${frameSkip}`;

    previewImg.src = previewStreamUrl;
    previewImg.hidden = false;
    previewPlaceholder.hidden = true;
    previewStartBtn.disabled = true;
    previewStartBtn.textContent = '播放中';
    previewStopBtn.disabled = false;
    previewStatusDot.className = 'preview-status-dot active';
    previewStatusText.textContent = '流式播放中';

    // 错误处理
    previewImg.onerror = function() {
        if (previewImg.src) {
            previewStatusDot.className = 'preview-status-dot error';
            previewStatusText.textContent = '连接失败';
            previewStartBtn.disabled = false;
            previewStartBtn.textContent = '重试';
            previewStopBtn.disabled = true;
        }
    };
}

previewStartBtn.addEventListener('click', startPreview);
previewStopBtn.addEventListener('click', stopPreview);

// 切出预览标签页时自动停止流
document.querySelectorAll('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
        const isLeavingPreview = document.getElementById('tab-preview').classList.contains('active');
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
        tab.classList.add('active');
        document.getElementById('tab-' + tab.dataset.tab).classList.add('active');

        if (isLeavingPreview && tab.dataset.tab !== 'preview') {
            stopPreview();
        }
    });
});

// ============ YOLO 中文标签 ============

const YOLO_LABELS_CN = {
    person: '人物', bicycle: '自行车', car: '汽车', motorcycle: '摩托车',
    airplane: '飞机', bus: '公交车', train: '火车', truck: '卡车',
    boat: '船只', 'traffic light': '红绿灯', 'fire hydrant': '消防栓',
    'stop sign': '停止标志', parkingmeter: '停车计时器', bench: '长椅',
    bird: '鸟', cat: '猫', dog: '狗', horse: '马', sheep: '羊',
    cow: '牛', elephant: '大象', bear: '熊', zebra: '斑马', giraffe: '长颈鹿',
    backpack: '背包', umbrella: '雨伞', handbag: '手提包', tie: '领带',
    suitcase: '行李箱', frisbee: '飞盘', skis: '滑雪板', snowboard: '滑雪板',
    'sports ball': '运动球', kite: '风筝', 'baseball bat': '棒球棒',
    'baseball glove': '棒球手套', skateboard: '滑板', surfboard: '冲浪板',
    'tennis racket': '网球拍', bottle: '瓶子', 'wine glass': '酒杯',
    cup: '杯子', fork: '叉子', knife: '刀', spoon: '勺子', bowl: '碗',
    banana: '香蕉', apple: '苹果', sandwich: '三明治', orange: '橙子',
    broccoli: '西兰花', carrot: '胡萝卜', 'hot dog': '热狗', pizza: '披萨',
    donut: '甜甜圈', cake: '蛋糕', chair: '椅子', couch: '沙发',
    'potted plant': '盆栽', bed: '床', 'dining table': '餐桌',
    toilet: '马桶', tv: '电视', laptop: '笔记本电脑', mouse: '鼠标',
    remote: '遥控器', keyboard: '键盘', 'cell phone': '手机',
    microwave: '微波炉', oven: '烤箱', toaster: '烤面包机', sink: '水槽',
    refrigerator: '冰箱', book: '书', clock: '时钟', vase: '花瓶',
    scissors: '剪刀', 'teddy bear': '泰迪熊', 'hair drier': '吹风机',
    toothbrush: '牙刷',
};

function cnLabel(label) {
    return YOLO_LABELS_CN[label.toLowerCase()] || label;
}

// ============ 工具函数 ============

function formatTime(seconds) {
    if (seconds == null) return '--:--';
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function escapeHtml(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}
