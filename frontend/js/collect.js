var TOTAL_IMAGES = 300;
var IMAGE_COUNT = 5;
var DISPLAY_SECONDS = 3;

var isCollecting = false;
var collectedGazePoints = [];

// ── Heatmap ────────────────────────────────────────────────────────
var HEATMAP_CONFIG = {
    radius: 50,
    maxOpacity: .5,
    minOpacity: 0,
    blur: .75
};
var heatmapInstance = null;
var heatmapOffsetX = 0;
var heatmapOffsetY = 0;
var lastTime = null;
var lastGaze = null;

// ── WebGazer initialization ──────────────────────────────────────

window.onload = async function () {
    await webgazer
        .setRegression('ridge')
        .setGazeListener(function (data) {
            if (data && typeof data.x === 'number' && typeof data.y === 'number' &&
                isFinite(data.x) && isFinite(data.y)) {
                if (isCollecting) {
                    collectedGazePoints.push({ x: data.x, y: data.y });
                    feedHeatmap(data);
                }
            }
        })
        .saveDataAcrossSessions(true)
        .begin();

    webgazer
        .showVideoPreview(true)
        .showPredictionPoints(true)
        .applyKalmanFilter(true);

    webgazer.removeMouseEventListeners();
    document.addEventListener('click', function (event) {
        webgazer.recordScreenPosition(event.clientX, event.clientY, 'click');
    });

    var canvas = document.getElementById('plotting_canvas');
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    canvas.style.position = 'fixed';

    document.getElementById('statusText').textContent = 'Ready';

    if (!localStorage.getItem('webgazer_calibrated')) {
        var choice = await swal({
            title: '尚未校准',
            text: '建议先完成校准再采集数据，以获得准确的注视预测。',
            buttons: {
                cancel: { text: '仍然采集', value: 'proceed' },
                confirm: { text: '去校准', value: 'calibrate' }
            }
        });
        if (choice === 'calibrate') {
            window.location.href = './calibration.html';
            return;
        }
    }

    document.getElementById('startBtn').addEventListener('click', startCollection);
};

window.onbeforeunload = function () {
    webgazer.end();
};

// ── Image Collection Flow ────────────────────────────────────────

async function startCollection() {
    var btn = document.getElementById('startBtn');
    btn.disabled = true;
    btn.textContent = '采集中...';

    var indices = pickRandomIndices(IMAGE_COUNT, TOTAL_IMAGES);
    var results = [];

    for (var n = 0; n < indices.length; n++) {
        var imageIndex = indices[n];
        document.getElementById('statusText').textContent =
            'Image ' + (n + 1) + '/' + IMAGE_COUNT + ' — Loading...';

        var result = await showAndCollect(imageIndex);
        results.push(result);

        document.getElementById('statusText').textContent =
            'Image ' + (n + 1) + '/' + IMAGE_COUNT + ' done (' +
            result.validGazePoints + ' valid points)';
    }

    btn.textContent = '发送中...';

    var payload = {
        timestamp: new Date().toISOString(),
        images: results
    };

    var jsonStr = JSON.stringify(payload, null, 2);
    var key = 'gaze_collection_' + payload.timestamp.replace(/[:.]/g, '-');
    localStorage.setItem(key, jsonStr);
    console.log('Saved payload to localStorage key:', key);

    downloadJSON(jsonStr, key + '.json');

    showLoading();

    try {
        var response = await fetch('http://127.0.0.1:8000/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        hideLoading();

        if (response.ok) {
            var result = await response.json();
            var label = result.final_label;
            var prob = (result.final_probability * 100).toFixed(1);
            var icon = label === 'ASD' ? 'warning' : 'success';
            await swal({
                title: '分析结果',
                text: label + ' (' + prob + '%)',
                icon: icon,
                buttons: { confirm: '完成' }
            });
        } else {
            await swal({
                title: '发送失败',
                text: '服务器返回状态: ' + response.status,
                icon: 'error',
                buttons: { confirm: '确定' }
            });
        }
    } catch (err) {
        hideLoading();
        await swal({
            title: '发送失败',
            text: '无法连接到服务器: ' + err.message,
            icon: 'error',
            buttons: { confirm: '确定' }
        });
    }

    document.getElementById('statusText').textContent = 'Done';
    btn.textContent = '重新采集';
    btn.disabled = false;
    btn.removeEventListener('click', startCollection);
    btn.addEventListener('click', function () {
        location.reload();
    });
}

// ── Show single image and collect gaze data ──────────────────────

function showAndCollect(imageIndex) {
    return new Promise(function (resolve) {
        var imagePath = './Images/' + imageIndex + '.png';
        var img = document.createElement('img');
        img.style.position = 'fixed';
        img.style.zIndex = '2';

        img.onload = function () {
            var origW = img.naturalWidth;
            var origH = img.naturalHeight;

            var scale = Math.min(window.innerWidth / origW, window.innerHeight / origH);
            var displayW = Math.round(origW * scale);
            var displayH = Math.round(origH * scale);

            img.style.left = Math.round((window.innerWidth - displayW) / 2) + 'px';
            img.style.top = Math.round((window.innerHeight - displayH) / 2) + 'px';
            img.style.width = displayW + 'px';
            img.style.height = displayH + 'px';

            collectedGazePoints = [];
            isCollecting = true;
            createHeatmap(img, displayW, displayH);
            lastTime = null;
            lastGaze = null;

            sleep(DISPLAY_SECONDS * 1000).then(function () {
                isCollecting = false;
                destroyHeatmap();

                var totalCollected = collectedGazePoints.length;
                var validPoints = filterPointsInImage(collectedGazePoints, img);

                var container = document.getElementById('imageContainer');
                if (img.parentNode) {
                    container.removeChild(img);
                }

                resolve({
                    imageIndex: imageIndex,
                    imageFile: imageIndex + '.png',
                    imageSize: { width: origW, height: origH },
                    displaySize: { width: displayW, height: displayH },
                    totalGazePoints: totalCollected,
                    validGazePoints: validPoints.length,
                    dataPoints: validPoints
                });
            });
        };

        img.onerror = function () {
            var container = document.getElementById('imageContainer');
            if (img.parentNode) {
                container.removeChild(img);
            }
            resolve({
                imageIndex: imageIndex,
                imageFile: imageIndex + '.png',
                imageSize: { width: 0, height: 0 },
                displaySize: { width: 0, height: 0 },
                totalGazePoints: 0,
                validGazePoints: 0,
                dataPoints: []
            });
        };

        img.src = imagePath;
        document.getElementById('imageContainer').appendChild(img);
    });
}

// ── Heatmap helpers ────────────────────────────────────────────────

function createHeatmap(imgElement, displayW, displayH) {
    var container = document.getElementById('heatmapContainer');
    var rect = imgElement.getBoundingClientRect();
    container.style.left = rect.left + 'px';
    container.style.top = rect.top + 'px';
    container.style.width = displayW + 'px';
    container.style.height = displayH + 'px';
    heatmapOffsetX = rect.left;
    heatmapOffsetY = rect.top;

    var config = {};
    for (var key in HEATMAP_CONFIG) {
        config[key] = HEATMAP_CONFIG[key];
    }
    config.container = container;
    heatmapInstance = h337.create(config);
}

function destroyHeatmap() {
    if (heatmapInstance) {
        document.getElementById('heatmapContainer').innerHTML = '';
        heatmapInstance = null;
    }
}

function feedHeatmap(data) {
    if (!heatmapInstance) return;
    var now = performance.now();
    if (lastGaze && lastTime !== null) {
        var duration = now - lastTime;
        heatmapInstance.addData({
            x: Math.floor(lastGaze.x - heatmapOffsetX),
            y: Math.floor(lastGaze.y - heatmapOffsetY),
            value: duration
        });
    }
    lastGaze = data;
    lastTime = now;
}

// ── Filter and map coordinates ───────────────────────────────────

function filterPointsInImage(points, imgElement) {
    var result = [];
    if (!points || points.length === 0) return result;

    var rect = imgElement.getBoundingClientRect();
    var displayW = rect.width;
    var displayH = rect.height;
    var origW = imgElement.naturalWidth;
    var origH = imgElement.naturalHeight;

    for (var i = 0; i < points.length; i++) {
        var sx = points[i].x;
        var sy = points[i].y;
        if (sx >= rect.left && sx <= rect.right && sy >= rect.top && sy <= rect.bottom) {
            result.push({
                x: Math.round((sx - rect.left) / displayW * origW),
                y: Math.round((sy - rect.top) / displayH * origH)
            });
        }
    }
    return result;
}

// ── Random index picker (no duplicates) ──────────────────────────

function pickRandomIndices(count, total) {
    var pool = [];
    for (var i = 1; i <= total; i++) {
        pool.push(i);
    }
    // Fisher-Yates shuffle, take first `count`
    for (var j = pool.length - 1; j > 0; j--) {
        var k = Math.floor(Math.random() * (j + 1));
        var tmp = pool[j];
        pool[j] = pool[k];
        pool[k] = tmp;
    }
    return pool.slice(0, count);
}

// ── Utilities ────────────────────────────────────────────────────

function downloadJSON(jsonStr, filename) {
    var blob = new Blob([jsonStr], { type: 'application/json' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

function showLoading() {
    document.getElementById('loadingOverlay').classList.add('active');
}

function hideLoading() {
    document.getElementById('loadingOverlay').classList.remove('active');
}

function sleep(ms) {
    return new Promise(function (resolve) {
        setTimeout(resolve, ms);
    });
}
