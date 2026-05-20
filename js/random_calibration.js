var sampleCount = 0;
var totalSamples = 50;
var currentPoint = null;

var POINT_SIZE = 15; // radius
var VIDEO_ZONE = { left: 0, top: 0, right: 340, bottom: 260 };
var NAVBAR_HEIGHT = 60;

// Help modal reference
var helpModal;

// ── WebGazer initialization ──────────────────────────────────────

window.onload = async function () {
    await webgazer
        .setRegression('ridge')
        .setGazeListener(function (data, clock) {
            // silent
        })
        .saveDataAcrossSessions(true)
        .begin();

    webgazer
        .showVideoPreview(true)
        .showPredictionPoints(true)
        .applyKalmanFilter(true);

    // Remove default mouse listeners so we control sampling explicitly
    webgazer.removeMouseEventListeners();

    // Full-screen canvas
    var canvas = document.getElementById('plotting_canvas');
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    canvas.style.position = 'fixed';

    // Show help modal on load
    helpModalShow();
};

window.onbeforeunload = function () {
    webgazer.end();
};

// ── Help Modal ────────────────────────────────────────────────────

function helpModalShow() {
    if (!helpModal) {
        helpModal = new bootstrap.Modal(document.getElementById('helpModal'));
    }
    helpModal.show();
}

// ── Random Position Generator ─────────────────────────────────────

function isInExclusionZone(x, y) {
    var margin = POINT_SIZE + 5;
    // Video preview zone (320x240 fixed at top-left)
    if (x < VIDEO_ZONE.right + margin && y < VIDEO_ZONE.bottom + margin) return true;
    // Navbar zone (starts at left:320, right of video, ~50px tall)
    if (x > VIDEO_ZONE.right - margin && y < NAVBAR_HEIGHT + margin) return true;
    return false;
}

function generateRandomPosition() {
    var xMin = POINT_SIZE + 20;
    var xMax = window.innerWidth - POINT_SIZE - 20;
    var yMin = POINT_SIZE + 20;
    var yMax = window.innerHeight - POINT_SIZE - 20;

    for (var attempt = 0; attempt < 200; attempt++) {
        var x = xMin + Math.random() * (xMax - xMin);
        var y = yMin + Math.random() * (yMax - yMin);
        if (!isInExclusionZone(x, y)) {
            return { x: Math.round(x), y: Math.round(y) };
        }
    }
    // Fallback: place in the safe lower-right region
    return {
        x: Math.round(Math.max(360, xMin) + Math.random() * (xMax - Math.max(360, xMin))),
        y: Math.round(Math.max(280, yMin) + Math.random() * (yMax - Math.max(280, yMin)))
    };
}

// ── Calibration Point Display ─────────────────────────────────────

function createCalibrationDot(x, y) {
    var dot = document.createElement('div');
    dot.style.width = (POINT_SIZE * 2) + 'px';
    dot.style.height = (POINT_SIZE * 2) + 'px';
    dot.style.borderRadius = '50%';
    dot.style.backgroundColor = 'red';
    dot.style.opacity = '0.7';
    dot.style.position = 'fixed';
    dot.style.left = (x - POINT_SIZE) + 'px';
    dot.style.top = (y - POINT_SIZE) + 'px';
    dot.style.zIndex = '3';
    dot.style.cursor = 'pointer';
    dot.style.border = '2px solid #900';
    return dot;
}

// ── Progress Display ──────────────────────────────────────────────

function updateProgress() {
    document.getElementById('Progress').innerHTML =
        '<a>Samples: ' + sampleCount + '/' + totalSamples + '</a>';
}

// ── Calibration Loop ──────────────────────────────────────────────

function startCalibration() {
    webgazer.clearData();
    sampleCount = 0;
    updateProgress();
    showNextPoint();
}

function showNextPoint() {
    if (currentPoint && currentPoint.parentNode) {
        currentPoint.parentNode.removeChild(currentPoint);
        currentPoint = null;
    }

    if (sampleCount >= totalSamples) {
        startPrecisionMeasurement();
        return;
    }

    var pos = generateRandomPosition();
    var dot = createCalibrationDot(pos.x, pos.y);
    dot.addEventListener('click', function () {
        onPointClick(pos.x, pos.y, dot);
    });
    currentPoint = dot;
    document.getElementById('calibrationContainer').appendChild(dot);
}

function onPointClick(x, y, dot) {
    webgazer.recordScreenPosition(x, y, 'click');
    sampleCount++;
    updateProgress();

    // Flash green feedback
    dot.style.backgroundColor = '#4caf50';
    dot.style.borderColor = '#2e7d32';
    dot.style.pointerEvents = 'none';

    setTimeout(function () {
        if (dot.parentNode) {
            dot.parentNode.removeChild(dot);
        }
        showNextPoint();
    }, 200);
}

// ── Precision Measurement ─────────────────────────────────────────

function startPrecisionMeasurement() {
    // Hide any remaining calibration points
    var container = document.getElementById('calibrationContainer');
    while (container.firstChild) {
        container.removeChild(container.firstChild);
    }
    currentPoint = null;

    // Show a center fixation dot
    var centerX = Math.round(window.innerWidth / 2);
    var centerY = Math.round(window.innerHeight / 2);
    var centerDot = createCalibrationDot(centerX, centerY);
    centerDot.style.backgroundColor = '#4caf50';
    centerDot.style.borderColor = '#2e7d32';
    centerDot.style.opacity = '1';
    centerDot.style.cursor = 'default';
    centerDot.style.zIndex = '3';
    document.getElementById('calibrationContainer').appendChild(centerDot);

    swal({
        title: 'Calculating accuracy',
        text: "Stare at the center dot for the next 5 seconds. Don't move your mouse.",
        closeOnEsc: false,
        allowOutsideClick: false,
        closeModal: true
    }).then(function () {
        store_points_variable();

        sleep(5000).then(function () {
            stop_storing_points_variable();
            var past50 = webgazer.getStoredPoints();
            var precision = calculatePrecision(past50);

            document.getElementById('Progress').innerHTML =
                '<a>Accuracy | ' + precision + '%</a>';

            // Remove center dot
            if (centerDot.parentNode) {
                centerDot.parentNode.removeChild(centerDot);
            }

            downloadJson(past50, precision);

            swal({
                title: 'Accuracy: ' + precision + '%',
                text: 'Data has been saved as JSON.',
                allowOutsideClick: false,
                buttons: {
                    cancel: 'Recalibrate',
                    confirm: true
                }
            }).then(function (isConfirm) {
                if (isConfirm) {
                    var c = document.getElementById('plotting_canvas');
                    c.getContext('2d').clearRect(0, 0, c.width, c.height);
                } else {
                    Restart();
                }
            });
        });
    });
}

// ── JSON Download ─────────────────────────────────────────────────

function downloadJson(past50, precision) {
    var dataPoints = [];
    var len = past50[0].length;
    for (var i = 0; i < len; i++) {
        dataPoints.push({ x: past50[0][i], y: past50[1][i] });
    }

    var json = {
        timestamp: new Date().toISOString(),
        precision: precision + '%',
        calibrationSamples: sampleCount,
        measurementDuration: '5s',
        measurementPoints: len,
        dataPoints: dataPoints
    };

    var blob = new Blob([JSON.stringify(json, null, 2)], { type: 'application/json' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'eye_data_' + formatTimestamp() + '.json';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

function formatTimestamp() {
    var d = new Date();
    var pad = function (n) { return n < 10 ? '0' + n : String(n); };
    return d.getFullYear() +
        pad(d.getMonth() + 1) +
        pad(d.getDate()) + '_' +
        pad(d.getHours()) +
        pad(d.getMinutes()) +
        pad(d.getSeconds());
}

// ── Utilities ─────────────────────────────────────────────────────

function sleep(time) {
    return new Promise(function (resolve) {
        setTimeout(resolve, time);
    });
}

function Restart() {
    document.getElementById('Progress').innerHTML = '<a>Ready to calibrate</a>';
    webgazer.clearData();
    sampleCount = 0;

    var container = document.getElementById('calibrationContainer');
    while (container.firstChild) {
        container.removeChild(container.firstChild);
    }
    currentPoint = null;

    var canvas = document.getElementById('plotting_canvas');
    canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);

    startCalibration();
}

function ClearCanvas() {
    var canvas = document.getElementById('plotting_canvas');
    canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}
