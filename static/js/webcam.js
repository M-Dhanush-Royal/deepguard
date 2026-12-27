/**
 * DeepGuard — Webcam Detection Module
 *
 * ============================================================
 * MODEL / API CONVENTION
 * ============================================================
 *
 * The trained Phase 8C model uses:
 *
 *     RAW MODEL OUTPUT = REAL PROBABILITY
 *
 * The backend detector converts that into:
 *
 *     real_probability = REAL probability
 *     fake_probability = FAKE probability
 *     confidence       = confidence of predicted class
 *     label             = REAL / FAKE
 *
 * IMPORTANT:
 * The frontend MUST NOT invert fake_probability again.
 *
 * Example:
 *
 *     real_probability = 0.92
 *     fake_probability = 0.08
 *     label = REAL
 *
 * means:
 *
 *     REAL = 92%
 *     FAKE = 8%
 *
 * ============================================================
 */

'use strict';


// ============================================================
// GLOBAL STATE
// ============================================================

let stream = null;
let detectionInterval = null;
let isDetecting = false;
let isAnalyzing = false;

let frameCounter = 0;
let recentResults = [];
let lastCaptureSize = { width: 640, height: 480 };

// ============================================================
// STAGE 10 — ADVANCED STATE
// ============================================================

// Last advanced detection result from API
let lastVerdictResult = null;
let lastRiskResult = null;
let lastTemporalMetrics = null;
let lastPersonTracks = [];

// Alert throttle: suppress consecutive identical risk-level alerts
let lastAlertRiskLevel = null;
let alertThrottleTimer = null;

const ANALYSIS_INTERVAL = 1500;
const API_TIMEOUT = 15000;


// ============================================================
// CAMERA ACCESS
// ============================================================

async function startCamera() {

    const video = document.getElementById('webcamVideo');

    if (!video) {
        console.error('webcamVideo element not found');
        return false;
    }

    if (
        !navigator.mediaDevices ||
        !navigator.mediaDevices.getUserMedia
    ) {
        showAlert(
            'Camera access is not supported by this browser.',
            'danger'
        );

        updateBadge(
            'Camera Unsupported',
            'fake'
        );

        return false;
    }

    try {

        stream =
            await navigator.mediaDevices.getUserMedia({

                video: {
                    width: {
                        ideal: 1280
                    },

                    height: {
                        ideal: 720
                    },

                    facingMode: 'user'
                },

                audio: false
            });


        video.srcObject = stream;


        await new Promise(resolve => {

            if (video.readyState >= 2) {
                resolve();
            }
            else {

                video.onloadedmetadata = () => {
                    resolve();
                };

            }

        });


        await video.play();


        updateBadge(
            'Camera Ready',
            'no-face'
        );

        updateStatus(
            'Camera Ready'
        );


        console.log(
            'DeepGuard camera started successfully'
        );


        return true;

    }
    catch (error) {

        console.error(
            'Camera error:',
            error
        );


        stopCamera();


        let message =
            'Could not access camera.';


        if (
            error.name ===
            'NotAllowedError'
        ) {

            message =
                'Camera permission was denied. Please allow camera access.';

        }
        else if (
            error.name ===
            'NotFoundError'
        ) {

            message =
                'No camera was found on this device.';

        }
        else if (
            error.name ===
            'NotReadableError'
        ) {

            message =
                'Camera is already being used by another application.';

        }
        else if (
            error.name ===
            'SecurityError'
        ) {

            message =
                'Camera access was blocked by browser security settings.';

        }


        showAlert(
            message,
            'danger'
        );


        updateBadge(
            'Camera Error',
            'fake'
        );


        updateStatus(
            'Camera Error'
        );


        return false;
    }
}


// ============================================================
// STOP CAMERA
// ============================================================

function stopCamera() {

    if (stream) {

        stream
            .getTracks()
            .forEach(track => {

                try {
                    track.stop();
                }
                catch (error) {

                    console.warn(
                        'Could not stop camera track:',
                        error
                    );

                }

            });

        stream = null;
    }


    const video =
        document.getElementById(
            'webcamVideo'
        );


    if (video) {

        video.pause();

        video.srcObject = null;
    }
}


// ============================================================
// CAPTURE WEBCAM FRAME
// ============================================================

function captureFrame() {

    const video =
        document.getElementById(
            'webcamVideo'
        );


    if (!video) {
        return null;
    }


    if (
        !video.videoWidth ||
        !video.videoHeight
    ) {

        return null;
    }


    const maxWidth = 640;
    let width = video.videoWidth;
    let height = video.videoHeight;

    if (width > maxWidth) {
        const scale = maxWidth / width;
        width = maxWidth;
        height = Math.round(height * scale);
    }

    const canvas =
        document.createElement(
            'canvas'
        );


    canvas.width = width;

    canvas.height = height;


    const ctx =
        canvas.getContext(
            '2d'
        );


    if (!ctx) {
        return null;
    }


    ctx.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    lastCaptureSize = { width, height };

    return canvas.toDataURL(
        'image/jpeg',
        0.92   // High quality — avoids JPEG artifacts that bias model toward FAKE
    );
}


// ============================================================
// START DETECTION
// ============================================================

async function startDetection() {

    const startBtn =
        document.getElementById(
            'startBtn'
        );

    const stopBtn =
        document.getElementById(
            'stopBtn'
        );


    if (isDetecting) {
        return;
    }


    if (!stream) {

        const cameraStarted =
            await startCamera();


        if (!cameraStarted) {
            return;
        }

    }


    isDetecting = true;
    isAnalyzing = false;

    if (window.DeepGuardBuzzer) {
        DeepGuardBuzzer.initAudio();
    }

    // Reset backend webcam detector, tracker, and temporal state
    try {
        await apiPost('/api/webcam/reset', {});
    } catch (e) {
        console.warn('Backend webcam reset notification warning:', e);
    }

    frameCounter = 0;
    recentResults = [];

    // Reset advanced state
    lastVerdictResult = null;
    lastRiskResult = null;
    lastTemporalMetrics = null;
    lastPersonTracks = [];
    lastAlertRiskLevel = null;


    if (startBtn) {
        startBtn.disabled = true;
    }


    if (stopBtn) {
        stopBtn.disabled = false;
    }


    updateBadge(
        'Scanning...',
        'no-face'
    );


    updateStatus(
        'Analyzing'
    );


    clearRecentDetections();
    clearOverlay();
    clearSecurityAlert();
    clearEvidence();

    console.log(
        'DeepGuard deepfake detection started'
    );


    // First analysis immediately.
    await analyzeFrame();


    if (!isDetecting) {
        return;
    }


    detectionInterval =
        setInterval(
            analyzeFrame,
            ANALYSIS_INTERVAL
        );
}


// ============================================================
// STOP DETECTION
// ============================================================

function stopDetection() {

    const startBtn =
        document.getElementById(
            'startBtn'
        );

    const stopBtn =
        document.getElementById(
            'stopBtn'
        );


    isDetecting = false;
    isAnalyzing = false;

    if (window.DeepGuardBuzzer) {
        DeepGuardBuzzer.stop();
    }

    // Reset backend state on stop
    apiPost('/api/webcam/reset', {}).catch(e => console.warn('Backend webcam reset on stop warning:', e));

    if (detectionInterval) {

        clearInterval(
            detectionInterval
        );

        detectionInterval = null;
    }


    if (startBtn) {
        startBtn.disabled = false;
    }


    if (stopBtn) {
        stopBtn.disabled = true;
    }


    updateBadge(
        'Stopped',
        'no-face'
    );


    updateStatus(
        'Idle'
    );


    clearOverlay();
    clearSecurityAlert();

    // Reset advanced telemetry state and panels
    lastPersonTracks = [];
    lastVerdictResult = null;
    lastRiskResult = null;
    lastTemporalMetrics = null;
    updatePersonTrackingPanel([]);
    updateVerdictPanel(null, 'Detection stopped', []);
    updateRiskPanel(null, null, null);
    updateTemporalPanel(null, null);

    console.log(
        'DeepGuard deepfake detection stopped'
    );
}


// ============================================================
// FRAME ANALYSIS
// ============================================================

async function analyzeFrame() {

    if (!isDetecting) {
        return;
    }


    /*
     * Prevent overlapping API requests.
     *
     * Without this, a slow request could finish after
     * a newer request and overwrite the UI with stale data.
     */

    if (isAnalyzing) {
        return;
    }


    const frameData =
        captureFrame();


    if (!frameData) {

        console.warn(
            'Could not capture webcam frame'
        );

        return;
    }


    isAnalyzing = true;


    try {

        const result =
            await apiPost(
                '/api/analyze-frame',
                {
                    image: frameData
                }
            );


        if (!isDetecting) {
            return;
        }


        const predictions =
            normalizePredictions(
                result
            );


        if (faceCount) {

            faceCount.textContent =
                predictions.length;
        }


        // ========================================================
        // NO FACE
        // ========================================================

        if (
            predictions.length === 0
        ) {

            updateBadge(
                'No Face',
                'no-face'
            );


            updateProbabilityGauge(
                null
            );


            const confidenceText =
                document.getElementById(
                    'confidenceText'
                );


            if (confidenceText) {

                confidenceText.textContent =
                    '—';
            }


            const modelMode =
                document.getElementById(
                    'modelMode'
                );


            if (modelMode) {

                modelMode.textContent =
                    'Trained';
            }


            clearOverlay();
            clearSecurityAlert();

            updateStatus(
                'No Face Detected'
            );

            // Reset advanced telemetry panels when no face is in frame
            lastPersonTracks = [];
            lastVerdictResult = null;
            lastRiskResult = null;
            lastTemporalMetrics = null;
            updatePersonTrackingPanel([]);
            updateVerdictPanel('NO_FACE', 'No face detected in video stream', []);
            updateRiskPanel('LOW', 0.0, { fake_prob: 0, temporal_instability: 0, uncertainty: 0, multi_face: 0 });
            updateTemporalPanel(null, null);


            return;
        }


        // ========================================================
        // PRIMARY FACE
        // ========================================================

        const primary =
            predictions[0];


        const realProbability =
            getRealProbability(
                primary
            );


        const fakeProbability =
            getFakeProbability(
                primary,
                realProbability
            );


        let label =
            normalizeLabel(
                primary.label
            );


        /*
         * Backend label is authoritative.
         *
         * Only derive a label if it is missing/invalid.
         */

        if (
            label !== 'REAL' &&
            label !== 'FAKE'
        ) {

            label =
                fakeProbability >
                    realProbability
                    ? 'FAKE'
                    : 'REAL';
        }


        let confidence =
            Number(
                primary.confidence
            );


        if (
            !Number.isFinite(
                confidence
            )
        ) {

            confidence =
                label === 'REAL'
                    ? realProbability
                    : fakeProbability;
        }


        confidence =
            clampProbability(
                confidence
            );


        const correctedPrediction = {

            ...primary,

            label,

            real_probability:
                realProbability,

            fake_probability:
                fakeProbability,

            confidence,

            is_demo:
                Boolean(
                    primary.is_demo
                )
        };


        // ========================================================
        // STAGE 10 — ADVANCED PANELS & OVERLAY
        // ========================================================

        // Store advanced data from API response
        lastVerdictResult = result.verdict || null;
        lastRiskResult = { risk_level: result.risk_level, risk_score: result.risk_score, components: result.risk_components } || null;
        lastTemporalMetrics = result.temporal_metrics || null;
        lastPersonTracks = result.person_tracks || [];

        // Determine authoritative application-level verdict
        const apiVerdict = result.verdict || (primary && primary.verdict) || null;
        const riskLevel = result.risk_level || null;
        const riskScore = typeof result.risk_score === 'number' ? result.risk_score : null;
        const consistency = typeof result.temporal_consistency === 'number' ? result.temporal_consistency : null;

        // =========================================================
        // WARM-UP GUARD
        // =========================================================
        // The temporal analyzer needs ≥3 frames before its metrics
        // are stable. During warm-up, suppress alarming verdicts so
        // the user doesn't see a false DEEPFAKE on frame 1 or 2.

        const hasMinObs = result.temporal_metrics?.has_min_observations === true;
        const sampleCount = result.temporal_metrics?.sample_count ?? 0;

        if (!hasMinObs) {
            frameCounter++;
            const fc = document.getElementById('frameCount');
            if (fc) fc.textContent = frameCounter;
            const faceCountEl = document.getElementById('faceCount');
            if (faceCountEl) faceCountEl.textContent = result.faces_detected ?? 0;

            updateBadge(`Calibrating… (${sampleCount}/3)`, 'no-face');
            updateStatus('Collecting baseline — hold still…');
            updateProbabilityGauge(null);
            updateVerdictPanel('CALIBRATING', `Baseline collection in progress — ${3 - sampleCount} frame(s) remaining`, []);
            updateRiskPanel('LOW', 0, {});
            updateTemporalPanel(null, result.temporal_metrics);

            // Draw face overlay so the user sees the box even during warm-up
            if (Array.isArray(result.predictions) && result.predictions.length > 0) {
                drawOverlay(result.predictions, result.person_tracks || [], 'CALIBRATING');
            }

            // isAnalyzing is reset in the finally block — do NOT set it here
            return;
        }

        let displayVerdict = apiVerdict;
        if (!displayVerdict || displayVerdict === 'UNKNOWN') {
            displayVerdict = fakeProbability >= 0.55 ? 'DEEPFAKE' : (fakeProbability >= 0.10 ? 'SUSPICIOUS' : 'REAL');
        } else if (displayVerdict === 'FAKE') {
            displayVerdict = 'DEEPFAKE';
        }

        // Count frame and update faceCount display
        frameCounter++;
        const frameCountEl = document.getElementById('frameCount');
        if (frameCountEl) frameCountEl.textContent = frameCounter;
        const faceCountEl2 = document.getElementById('faceCount');
        if (faceCountEl2) faceCountEl2.textContent = predictions.length;

        // ========================================================
        // UPDATE MAIN UI WITH APPLICATION VERDICT
        // ========================================================

        updateProbabilityGauge(
            fakeProbability
        );

        const verdictClass = displayVerdict === 'DEEPFAKE' ? 'fake'
            : displayVerdict === 'SUSPICIOUS' ? 'suspicious'
                : 'real';
        updateBadge(
            displayVerdict,
            verdictClass
        );

        const confidenceText =
            document.getElementById(
                'confidenceText'
            );

        if (confidenceText) {
            confidenceText.textContent =
                formatPercent(
                    confidence
                );
        }

        const modelMode =
            document.getElementById(
                'modelMode'
            );

        if (modelMode) {
            modelMode.textContent =
                correctedPrediction.is_demo
                    ? 'Demo'
                    : 'Trained';
        }

        const latencyEl = document.getElementById('latencyText');
        if (latencyEl && result.inference_ms !== undefined && result.inference_ms !== null) {
            latencyEl.textContent = `${result.inference_ms} ms`;
        }

        if (displayVerdict === 'DEEPFAKE') {
            updateStatus('⚠️ Deepfake Detected');
        } else if (displayVerdict === 'SUSPICIOUS') {
            updateStatus('⚡ Suspicious Activity');
        } else {
            updateStatus('Face Analyzed');
        }

        // Draw face overlay with person IDs and security colors
        drawOverlay(
            predictions,
            lastPersonTracks,
            apiVerdict
        );

        // Update advanced panels
        updateVerdictPanel(apiVerdict, result.verdict_reasoning, result.verdict_flags);
        updateRiskPanel(riskLevel, riskScore, result.risk_components);
        updateTemporalPanel(consistency, result.temporal_metrics);
        updatePersonTrackingPanel(lastPersonTracks);

        // Security Alert & Evidence Capture
        const currentTimestamp = result.timestamp || new Date().toLocaleTimeString();
        if (riskLevel === 'HIGH' || riskLevel === 'CRITICAL' || apiVerdict === 'DEEPFAKE') {
            updateSecurityAlert(apiVerdict || label, riskLevel, currentTimestamp, lastPersonTracks, riskScore);
            addEvidenceFrame(frameData, currentTimestamp, lastPersonTracks, apiVerdict || label, riskLevel, riskScore, result.verdict_reasoning);

            // Throttled notification
            if (lastAlertRiskLevel !== riskLevel) {
                lastAlertRiskLevel = riskLevel;
                clearTimeout(alertThrottleTimer);

                let pId = null;
                if (Array.isArray(lastPersonTracks) && lastPersonTracks.length > 0 && lastPersonTracks[0].person_id !== undefined) {
                    const id = lastPersonTracks[0].person_id;
                    pId = id < 10 ? `PERSON 0${id}` : `PERSON ${id}`;
                }

                if (typeof window.showSecurityAlert === 'function') {
                    window.showSecurityAlert({
                        verdict: apiVerdict || label,
                        risk_level: riskLevel,
                        risk_score: riskScore,
                        person: pId || 'PERSON 01',
                        timestamp: currentTimestamp
                    }, 5000);
                } else {
                    const emoji = riskLevel === 'CRITICAL' ? '🚨' : '⚠️';
                    showAlert(
                        `${emoji} ${riskLevel} RISK — ${apiVerdict || label} | Score: ${(riskScore * 100).toFixed(0)}%`,
                        riskLevel === 'CRITICAL' ? 'danger' : 'warning',
                        4000
                    );
                }
                alertThrottleTimer = setTimeout(() => { lastAlertRiskLevel = null; }, 10000);
            }
        } else if (apiVerdict === 'SUSPICIOUS') {
            updateSecurityAlert(apiVerdict, riskLevel, currentTimestamp, lastPersonTracks, riskScore);
            addEvidenceFrame(frameData, currentTimestamp, lastPersonTracks, apiVerdict, riskLevel, riskScore);
            lastAlertRiskLevel = null;
        } else {
            clearSecurityAlert();
            lastAlertRiskLevel = null;
        }

        // ========================================================
        // AUDIBLE SECURITY BUZZER / ALARM
        // ========================================================

        if (window.DeepGuardBuzzer) {
            DeepGuardBuzzer.handleDetectionResult({
                verdict: apiVerdict || label,
                risk_level: riskLevel,
                fake_probability: fakeProbability
            });
        }

        // ========================================================
        // RECENT DETECTIONS
        // ========================================================

        correctedPrediction.timestamp = currentTimestamp;
        if (Array.isArray(lastPersonTracks) && lastPersonTracks.length > 0 && lastPersonTracks[0].person_id !== undefined) {
            const id = lastPersonTracks[0].person_id;
            correctedPrediction.pIdText = id < 10 ? `PERSON 0${id}` : `PERSON ${id}`;
        }
        if (apiVerdict) {
            correctedPrediction.verdict = apiVerdict;
        }
        if (riskLevel) {
            correctedPrediction.riskLevel = riskLevel;
        }

        addRecentDetection(correctedPrediction);


    }
    catch (error) {

        console.error(
            'DeepGuard analysis error:',
            error
        );


        if (isDetecting) {

            updateStatus(
                'Analysis Error'
            );
        }

    }
    finally {

        isAnalyzing = false;
    }
}


// ============================================================
// NORMALIZE API PREDICTIONS
// ============================================================

function normalizePredictions(result) {

    if (!result) {
        return [];
    }


    /*
     * Expected API format:
     *
     * {
     *     predictions: [...]
     * }
     *
     * Some backends may return a single prediction.
     */

    let predictions =
        Array.isArray(
            result.predictions
        )
            ? result.predictions
            : [];


    /*
     * Normalize every prediction.
     */

    return predictions.map(
        prediction => {

            const realProbability =
                getRealProbability(
                    prediction
                );


            const fakeProbability =
                getFakeProbability(
                    prediction,
                    realProbability
                );


            let label =
                normalizeLabel(
                    prediction.label
                );


            if (
                label !== 'REAL' &&
                label !== 'FAKE'
            ) {

                label =
                    fakeProbability >
                        realProbability
                        ? 'FAKE'
                        : 'REAL';
            }


            let confidence =
                Number(
                    prediction.confidence
                );


            if (
                !Number.isFinite(
                    confidence
                )
            ) {

                confidence =
                    label === 'REAL'
                        ? realProbability
                        : fakeProbability;
            }


            return {

                ...prediction,

                label,

                real_probability:
                    realProbability,

                fake_probability:
                    fakeProbability,

                confidence:
                    clampProbability(
                        confidence
                    )
            };

        }
    );
}


// ============================================================
// REAL PROBABILITY
// ============================================================

function getRealProbability(
    prediction
) {

    if (!prediction) {
        return 0;
    }


    /*
     * PRIMARY SOURCE
     *
     * Backend explicitly returns:
     *
     * real_probability
     */

    const real =
        Number(
            prediction.real_probability
        );


    if (
        Number.isFinite(
            real
        )
    ) {

        return clampProbability(
            real
        );
    }


    /*
     * Compatibility fallback:
     *
     * If an older API only sends fake_probability,
     * derive REAL probability.
     *
     * This fallback should not normally be used.
     */

    const fake =
        Number(
            prediction.fake_probability
        );


    if (
        Number.isFinite(
            fake
        )
    ) {

        return clampProbability(
            1 - fake
        );
    }


    return 0;
}


// ============================================================
// FAKE PROBABILITY
// ============================================================

function getFakeProbability(
    prediction,
    realProbability = null
) {

    if (!prediction) {
        return 0;
    }


    /*
     * PRIMARY SOURCE
     *
     * Backend explicitly returns:
     *
     * fake_probability
     */

    const fake =
        Number(
            prediction.fake_probability
        );


    if (
        Number.isFinite(
            fake
        )
    ) {

        return clampProbability(
            fake
        );
    }


    /*
     * Fallback:
     *
     * fake = 1 - real
     */

    const real =
        realProbability !== null
            ? realProbability
            : getRealProbability(
                prediction
            );


    return clampProbability(
        1 - real
    );
}


// ============================================================
// API POST
// ============================================================

async function apiPost(
    url,
    data
) {

    const controller =
        new AbortController();


    const timeout =
        setTimeout(
            () => {
                controller.abort();
            },
            API_TIMEOUT
        );


    try {

        const response =
            await fetch(
                url,
                {

                    method: 'POST',

                    headers: {
                        'Content-Type':
                            'application/json',

                        'Accept':
                            'application/json'
                    },

                    body:
                        JSON.stringify(
                            data
                        ),

                    credentials:
                        'same-origin',

                    signal:
                        controller.signal
                }
            );


        let responseData;


        const contentType =
            response.headers.get(
                'content-type'
            ) || '';


        if (
            contentType.includes(
                'application/json'
            )
        ) {

            responseData =
                await response.json();

        }
        else {

            const text =
                await response.text();

            throw new Error(
                `Server returned non-JSON response: ${text.substring(0, 300)}`
            );
        }


        if (!response.ok) {

            const message =
                responseData &&
                    (
                        responseData.message ||
                        responseData.error
                    )
                    ? (
                        responseData.message ||
                        responseData.error
                    )
                    : `HTTP ${response.status}`;

            throw new Error(
                message
            );
        }


        /*
         * Backend may wrap successful data.
         *
         * If result is inside "data", use it.
         */

        if (
            responseData &&
            responseData.data &&
            typeof responseData.data ===
            'object'
        ) {

            return responseData.data;
        }


        return responseData;

    }
    catch (error) {

        if (
            error.name ===
            'AbortError'
        ) {

            throw new Error(
                'Analysis request timed out.'
            );
        }


        throw error;

    }
    finally {

        clearTimeout(
            timeout
        );
    }
}


// ============================================================
// UI — BADGE
// ============================================================

function updateBadge(
    text,
    className
) {

    const badge =
        document.getElementById(
            'detectionBadge'
        );


    const badgeText =
        document.getElementById(
            'badgeText'
        );


    if (
        !badge ||
        !badgeText
    ) {

        return;
    }


    badge.className =
        `detection-badge ${className}`;


    badgeText.textContent =
        text;
}


// ============================================================
// UI — STATUS
// ============================================================

function updateStatus(
    text
) {

    const element =
        document.getElementById(
            'statusText'
        );


    if (element) {

        element.textContent =
            text;
    }
}


// ============================================================
// UI — PROBABILITY GAUGE
// ============================================================

function updateProbabilityGauge(
    fakeProbability
) {

    const gauge =
        document.getElementById(
            'probGauge'
        );


    const valueElement =
        document.getElementById(
            'probValue'
        );


    if (
        !gauge ||
        !valueElement
    ) {

        return;
    }


    if (
        fakeProbability === null ||
        fakeProbability === undefined ||
        !Number.isFinite(
            Number(
                fakeProbability
            )
        )
    ) {

        gauge.style.width =
            '0%';


        gauge.className =
            'gauge-fill low';


        valueElement.className =
            'gauge-value neutral';


        valueElement.textContent =
            '—';


        return;
    }


    const probability =
        clampProbability(
            Number(
                fakeProbability
            )
        );


    const percent =
        probability * 100;


    gauge.style.width =
        `${percent}%`;


    if (percent < 30) {

        gauge.className =
            'gauge-fill low';


        valueElement.className =
            'gauge-value real';

    }
    else if (percent < 60) {

        gauge.className =
            'gauge-fill medium';


        valueElement.className =
            'gauge-value neutral';

    }
    else {

        gauge.className =
            'gauge-fill high';


        valueElement.className =
            'gauge-value fake';
    }


    valueElement.textContent =
        `${percent.toFixed(1)}%`;
}


// ============================================================
// RECENT DETECTIONS
// ============================================================

function addRecentDetection(
    prediction
) {

    recentResults.unshift(
        prediction
    );


    if (
        recentResults.length > 5
    ) {

        recentResults.pop();
    }


    const container =
        document.getElementById(
            'recentDetections'
        );


    if (!container) {
        return;
    }


    container.innerHTML =
        recentResults
            .map(
                result => {

                    const fakeProbability =
                        getFakeProbability(
                            result
                        );

                    const effectiveVerdict = normalizeLabel(
                        result.verdict || (fakeProbability !== null && Number.isFinite(fakeProbability) ? (fakeProbability >= 0.55 ? 'DEEPFAKE' : fakeProbability >= 0.10 ? 'SUSPICIOUS' : 'REAL') : result.label)
                    );
                    const displayLabel = effectiveVerdict === 'FAKE' ? 'DEEPFAKE' : effectiveVerdict;

                    let confidence =
                        Number(
                            result.confidence
                        );

                    if (
                        !Number.isFinite(
                            confidence
                        )
                    ) {

                        confidence =
                            displayLabel === 'REAL'
                                ? getRealProbability(
                                    result
                                )
                                : fakeProbability;
                    }

                    const verdictClass =
                        displayLabel === 'DEEPFAKE'
                            ? 'verdict-deepfake'
                            : displayLabel === 'SUSPICIOUS'
                                ? 'verdict-suspicious'
                                : 'verdict-real';

                    const timestamp = result.timestamp || new Date().toLocaleTimeString();
                    const sourceText = result.pIdText || 'SENSOR';

                    return `
                        <div class="recent-detection-item">
                            <div style="display:flex; align-items:center; gap:8px;">
                                <span style="font-family:'JetBrains Mono', monospace; font-size:11px; color:#A1A1AA;">${escapeHtml(timestamp)}</span>
                                <span style="font-family:'JetBrains Mono', monospace; font-size:10px; font-weight:700; color:#E5E5E5; background:#141416; padding:2px 6px; border-radius:4px; border:1px solid #27272A;">${escapeHtml(sourceText)}</span>
                                <span class="verdict-label ${verdictClass}" style="font-size:10px; padding:2px 8px; width:fit-content;">
                                    ${escapeHtml(displayLabel)}
                                </span>
                            </div>
                            <span style="font-family:'JetBrains Mono', monospace; font-size:12px; color:var(--dg-text-white); font-weight:600;">
                                ${fakeProbability !== null && Number.isFinite(fakeProbability) ? formatPercent(fakeProbability) + ' Fake' : ''}
                            </span>
                        </div>
                    `;
                }
            )
            .join('');
}


// ============================================================
// CLEAR RECENT DETECTIONS
// ============================================================

function clearRecentDetections() {

    recentResults = [];

    const container =
        document.getElementById(
            'recentDetections'
        );

    if (!container) {
        return;
    }

    container.innerHTML = `
        <div class="evidence-empty-state">
            NO ACTIVE SECURITY EVENTS
        </div>
    `;
}


// ============================================================
// CANVAS OVERLAY & FACE TRACKING VISUALIZATION
// ============================================================

function calculateBBoxIoU(boxA, boxB) {
    if (!boxA || !boxB || boxA.length < 4 || boxB.length < 4) return 0;
    const xA = Math.max(boxA[0], boxB[0]);
    const yA = Math.max(boxA[1], boxB[1]);
    const xB = Math.min(boxA[0] + boxA[2], boxB[0] + boxB[2]);
    const yB = Math.min(boxA[1] + boxA[3], boxB[1] + boxB[3]);
    const interArea = Math.max(0, xB - xA) * Math.max(0, yB - yA);
    const boxAArea = boxA[2] * boxA[3];
    const boxBArea = boxB[2] * boxB[3];
    const unionArea = boxAArea + boxBArea - interArea;
    return unionArea > 0 ? interArea / unionArea : 0;
}

function drawOverlay(
    predictions,
    personTracks = [],
    authoritativeVerdict = null
) {
    const canvas =
        document.getElementById(
            'overlayCanvas'
        );

    const video =
        document.getElementById(
            'webcamVideo'
        );

    if (
        !canvas ||
        !video
    ) {
        return;
    }

    if (
        !video.videoWidth ||
        !video.videoHeight
    ) {
        return;
    }

    canvas.width =
        video.videoWidth;

    canvas.height =
        video.videoHeight;

    const ctx =
        canvas.getContext(
            '2d'
        );

    if (!ctx) {
        return;
    }

    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    const capW = lastCaptureSize.width > 0 ? lastCaptureSize.width : canvas.width;
    const capH = lastCaptureSize.height > 0 ? lastCaptureSize.height : canvas.height;
    const scaleX = canvas.width / capW;
    const scaleY = canvas.height / capH;

    predictions.forEach(
        (prediction, index) => {
            if (
                !prediction.bbox ||
                prediction.bbox.length < 4
            ) {
                return;
            }

            const [
                rawX,
                rawY,
                rawW,
                rawH
            ] =
                prediction.bbox;

            const x = Number(rawX) * scaleX;
            const y = Number(rawY) * scaleY;
            const w = Number(rawW) * scaleX;
            const h = Number(rawH) * scaleY;

            // Correlate with tracker person ID if available
            let personLabel = '';
            let trackVerdict = null;

            if (Array.isArray(personTracks) && personTracks.length > 0) {
                // Best IoU match with tracker's last_bbox using IoU >= 0.40
                let bestTrack = null;
                let bestIoU = 0.40;
                for (const trk of personTracks) {
                    if (trk.last_bbox && trk.last_bbox.length >= 4) {
                        const iou = calculateBBoxIoU(prediction.bbox, trk.last_bbox);
                        if (iou >= bestIoU) {
                            bestIoU = iou;
                            bestTrack = trk;
                        }
                    }
                }
                const matched = bestTrack || (index < personTracks.length ? personTracks[index] : personTracks[0]);
                if (matched && matched.person_id !== undefined) {
                    const pid = matched.person_id;
                    personLabel = pid < 10 ? `PERSON 0${pid}` : `PERSON ${pid}`;
                    trackVerdict = matched.verdict;
                }
            }

            // Prioritize application-level verdict:
            // 1. Matched person track verdict
            // 2. Prediction's attached verdict
            // 3. Overall authoritative verdict (from verdict engine)
            // 4. Derived application-level verdict from fake_probability (0.40 / 0.10)
            // 5. Fallback label
            let rawVerdict = trackVerdict || prediction.verdict || authoritativeVerdict;
            if (!rawVerdict && prediction.fake_probability !== undefined && prediction.fake_probability !== null) {
                const fp = Number(prediction.fake_probability);
                if (Number.isFinite(fp)) {
                    rawVerdict = fp >= 0.40 ? 'DEEPFAKE' : (fp >= 0.10 ? 'SUSPICIOUS' : 'REAL');
                }
            }
            if (!rawVerdict) {
                rawVerdict = prediction.label;
            }
            let effectiveLabel = normalizeLabel(rawVerdict);
            if (effectiveLabel === 'FAKE') {
                effectiveLabel = 'DEEPFAKE';
            }

            const isDeepfake =
                effectiveLabel === 'FAKE' ||
                effectiveLabel === 'DEEPFAKE';

            const isSuspicious =
                effectiveLabel === 'SUSPICIOUS';

            const isReal =
                effectiveLabel === 'REAL';

            const realProbability =
                getRealProbability(
                    prediction
                );

            const fakeProbability =
                getFakeProbability(
                    prediction,
                    realProbability
                );

            let confidence =
                Number(
                    prediction.confidence
                );

            if (
                !Number.isFinite(
                    confidence
                )
            ) {
                confidence =
                    isReal
                        ? realProbability
                        : fakeProbability;
            }

            confidence =
                clampProbability(
                    confidence
                );

            // Strict DeepGuard security colors
            const strokeColor =
                isDeepfake
                    ? '#EF4444'
                    : isSuspicious
                        ? '#F59E0B'
                        : '#10B981';

            const fillColor =
                isDeepfake
                    ? 'rgba(239, 68, 68, 0.90)'
                    : isSuspicious
                        ? 'rgba(245, 158, 11, 0.90)'
                        : 'rgba(16, 185, 129, 0.90)';

            // Thin professional bounding box
            ctx.strokeStyle = strokeColor;
            ctx.lineWidth = 2;
            ctx.strokeRect(
                x,
                y,
                w,
                h
            );

            // Subtle Technical Corner Accents
            const cornerLen = Math.min(12, w / 4, h / 4);
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.moveTo(x, y + cornerLen);
            ctx.lineTo(x, y);
            ctx.lineTo(x + cornerLen, y);
            ctx.stroke();

            ctx.beginPath();
            ctx.moveTo(x + w - cornerLen, y);
            ctx.lineTo(x + w, y);
            ctx.lineTo(x + w, y + cornerLen);
            ctx.stroke();

            ctx.beginPath();
            ctx.moveTo(x, y + h - cornerLen);
            ctx.lineTo(x, y + h);
            ctx.lineTo(x + cornerLen, y + h);
            ctx.stroke();

            ctx.beginPath();
            ctx.moveTo(x + w - cornerLen, y + h);
            ctx.lineTo(x + w, y + h);
            ctx.lineTo(x + w, y + h - cornerLen);
            ctx.stroke();

            // Label Tag
            const labelText = personLabel
                ? `${personLabel} • ${effectiveLabel} ${(confidence * 100).toFixed(0)}%`
                : `${effectiveLabel} ${(confidence * 100).toFixed(0)}%`;

            ctx.font =
                '600 12px Inter, sans-serif';

            const textWidth =
                ctx.measureText(
                    labelText
                ).width;

            const labelY =
                Math.max(
                    26,
                    y
                );

            ctx.fillStyle =
                fillColor;

            ctx.fillRect(
                x,
                labelY - 24,
                textWidth + 14,
                22
            );

            ctx.fillStyle =
                '#FFFFFF';

            ctx.fillText(
                labelText,
                x + 7,
                labelY - 8
            );
        }
    );
}


// ============================================================
// CLEAR OVERLAY
// ============================================================

function clearOverlay() {

    const canvas =
        document.getElementById(
            'overlayCanvas'
        );


    if (!canvas) {
        return;
    }


    const ctx =
        canvas.getContext(
            '2d'
        );


    if (ctx) {

        ctx.clearRect(
            0,
            0,
            canvas.width,
            canvas.height
        );
    }
}


// ============================================================
// PROBABILITY HELPERS
// ============================================================

function clampProbability(
    value
) {

    if (
        !Number.isFinite(
            value
        )
    ) {

        return 0;
    }


    return Math.min(
        1,
        Math.max(
            0,
            value
        )
    );
}


// ============================================================
// LABEL HELPERS
// ============================================================

function normalizeLabel(
    label
) {

    if (!label) {
        return 'UNKNOWN';
    }


    return String(
        label
    )
        .trim()
        .toUpperCase();
}


function getStatusClass(
    label
) {

    const normalized =
        normalizeLabel(
            label
        );


    if (
        normalized ===
        'FAKE' ||
        normalized ===
        'DEEPFAKE'
    ) {

        return 'fake';
    }


    if (
        normalized ===
        'SUSPICIOUS'
    ) {

        return 'suspicious';
    }


    if (
        normalized ===
        'REAL'
    ) {

        return 'real';
    }


    return 'no-face';
}


function getLabel(
    label
) {

    const normalized =
        normalizeLabel(
            label
        );


    if (
        normalized ===
        'FAKE' ||
        normalized ===
        'DEEPFAKE'
    ) {

        return 'DEEPFAKE';
    }


    if (
        normalized ===
        'SUSPICIOUS'
    ) {

        return 'SUSPICIOUS';
    }


    if (
        normalized ===
        'REAL'
    ) {

        return 'REAL';
    }


    if (
        normalized ===
        'NO_FACE'
    ) {

        return 'NO FACE';
    }


    return normalized;
}


// ============================================================
// PERCENTAGE FORMAT
// ============================================================

function formatPercent(
    value
) {

    const probability =
        clampProbability(
            Number(
                value
            )
        );


    return `${(
        probability * 100
    ).toFixed(1)}%`;
}


// ============================================================
// PAGE CLEANUP
// ============================================================

window.addEventListener(
    'beforeunload',
    () => {

        stopDetection();

        stopCamera();

    }
);


// ============================================================
// OPTIONAL GLOBAL EXPORTS
// ============================================================
//
// These make the functions available to HTML buttons such as:
//
// onclick="startCamera()"
// onclick="startDetection()"
// onclick="stopDetection()"
// onclick="stopCamera()"
//

window.startCamera =
    startCamera;

window.stopCamera =
    stopCamera;

window.startDetection =
    startDetection;

window.stopDetection =
    stopDetection;

window.captureFrame =
    captureFrame;

window.analyzeFrame =
    analyzeFrame;


// ============================================================
// STAGE 10 — ADVANCED PANEL RENDERERS
// ============================================================

/**
 * Update the three-tier verdict panel.
 *
 * @param {string} verdict   - 'REAL' | 'SUSPICIOUS' | 'DEEPFAKE' | null
 * @param {string} reasoning - Human-readable reasoning string
 * @param {string[]} flags   - Array of verdict flags
 */
function updateVerdictPanel(verdict, reasoning, flags) {
    const panel = document.getElementById('verdictPanel');

    if (!panel) {
        return;
    }

    const labelEl = panel.querySelector('[data-verdict-label]');
    const reasonEl = panel.querySelector('[data-verdict-reason]');
    const flagsEl = panel.querySelector('[data-verdict-flags]');

    if (labelEl) {
        labelEl.textContent = verdict || '—';
        labelEl.className = 'verdict-label';

        if (verdict === 'DEEPFAKE') {
            labelEl.classList.add('verdict-deepfake');
        } else if (verdict === 'SUSPICIOUS') {
            labelEl.classList.add('verdict-suspicious');
        } else if (verdict === 'REAL') {
            labelEl.classList.add('verdict-real');
        }
    }

    if (reasonEl) {
        reasonEl.textContent = reasoning || 'Live facial integrity monitoring active';
    }

    if (flagsEl) {
        const flagList = Array.isArray(flags) ? flags : [];
        flagsEl.innerHTML = flagList
            .map(f => `<span class="verdict-flag">${f}</span>`)
            .join('');
    }

    panel.style.display = 'block';
}


/**
 * Update the risk score panel.
 *
 * @param {string|null} riskLevel  - 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
 * @param {number|null} riskScore  - float [0, 1]
 * @param {object} components - risk score breakdown dict
 */
function updateRiskPanel(riskLevel, riskScore, components) {
    const panel = document.getElementById('riskPanel');

    if (!panel) {
        return;
    }

    if (!riskLevel && typeof riskScore !== 'number') {
        panel.style.display = 'none';
        return;
    }

    const levelEl = panel.querySelector('[data-risk-level]');
    const barEl = panel.querySelector('[data-risk-bar]');
    const scoreEl = panel.querySelector('[data-risk-score]');

    const normLevel = (riskLevel || 'LOW').toUpperCase();

    if (levelEl) {
        levelEl.textContent = normLevel;
        levelEl.className = 'risk-level-badge risk-' + normLevel.toLowerCase();
    }

    if (typeof riskScore === 'number') {
        const pct = Math.round(riskScore * 100);
        if (scoreEl) {
            scoreEl.textContent = pct + '%';
        }
        if (barEl) {
            barEl.style.width = pct + '%';
            barEl.style.backgroundColor =
                normLevel === 'CRITICAL' || normLevel === 'HIGH' ? '#EF4444' :
                    normLevel === 'MEDIUM' ? '#F59E0B' :
                        '#10B981';
        }
    } else {
        if (scoreEl) {
            scoreEl.textContent = '—';
        }
        if (barEl) {
            barEl.style.width = '0%';
        }
    }

    panel.style.display = 'block';
}


/**
 * Update the temporal consistency panel.
 *
 * @param {number|null} consistency    - float [0, 1]
 * @param {object|null} temporalMetrics - dict from TemporalAnalyzer
 */
function updateTemporalPanel(consistency, temporalMetrics) {
    const panel = document.getElementById('temporalPanel');

    if (!panel) {
        return;
    }

    if (typeof consistency !== 'number' && !temporalMetrics) {
        panel.style.display = 'none';
        return;
    }

    const barEl = panel.querySelector('[data-temporal-bar]');
    const scoreEl = panel.querySelector('[data-temporal-score]');
    const flipEl = panel.querySelector('[data-flip-rate]');
    const varianceEl = panel.querySelector('[data-prob-variance]');
    const sampleEl = panel.querySelector('[data-sample-count]');

    if (typeof consistency === 'number') {
        const pct = (consistency * 100).toFixed(1);
        const barPct = Math.round(consistency * 100);

        if (scoreEl) {
            scoreEl.textContent = pct + '%';
        }

        if (barEl) {
            barEl.style.width = barPct + '%';
            barEl.style.backgroundColor =
                barPct >= 85 ? '#10B981' :
                    barPct >= 50 ? '#F59E0B' :
                        '#EF4444';
        }
    } else {
        if (scoreEl) {
            scoreEl.textContent = 'TEMPORAL DATA UNAVAILABLE';
        }
        if (barEl) {
            barEl.style.width = '0%';
        }
    }

    if (temporalMetrics) {
        if (flipEl) {
            flipEl.textContent = typeof temporalMetrics.flip_rate === 'number'
                ? ((temporalMetrics.flip_rate) * 100).toFixed(1) + '%'
                : '—';
        }
        if (varianceEl) {
            varianceEl.textContent = typeof temporalMetrics.probability_variance === 'number'
                ? (temporalMetrics.probability_variance).toFixed(4)
                : '—';
        }
        if (sampleEl) {
            sampleEl.textContent = temporalMetrics.sample_count !== undefined
                ? temporalMetrics.sample_count
                : '—';
        }
    } else {
        if (flipEl) flipEl.textContent = '—';
        if (varianceEl) varianceEl.textContent = '—';
        if (sampleEl) sampleEl.textContent = '—';
    }

    panel.style.display = 'block';
}


/**
 * Update the person tracking panel.
 *
 * @param {Array} personTracks - list of PersonState.to_dict() objects
 */
function updatePersonTrackingPanel(personTracks, overallRisk = null) {
    const panel = document.getElementById('personTrackingPanel');

    if (!panel) {
        return;
    }

    const listEl = panel.querySelector('[data-person-list]');
    const countEl = panel.querySelector('[data-person-count]');

    if (!listEl) {
        return;
    }

    const tracks = Array.isArray(personTracks) ? personTracks : [];

    if (countEl) {
        countEl.textContent = tracks.length;
    }

    // 0 people state
    if (tracks.length === 0) {
        listEl.innerHTML = `
            <div class="dg-person-empty">
                <span>👤</span> NO FACE DETECTED
            </div>
        `;
        panel.style.display = 'block';
        return;
    }

    // 1 or multiple people: render unified dg-person-card
    listEl.innerHTML = tracks.map(track => {
        const rawId = track.person_id !== undefined ? track.person_id : 1;
        const pidStr = rawId < 10 ? `PERSON 0${rawId}` : `PERSON ${rawId}`;
        const verdict = track.verdict || 'REAL';
        const fakeProb = track.running_fake_probability !== undefined ? track.running_fake_probability : 0.0;
        const fakeProbPct = (fakeProb * 100).toFixed(1) + '%';
        const confPct = ((1 - fakeProb) > fakeProb ? (1 - fakeProb) : fakeProb);
        const confStr = (confPct * 100).toFixed(1) + '%';

        // Person risk assessment
        const riskLevel = track.risk_level || (verdict === 'DEEPFAKE' ? 'HIGH' : (verdict === 'SUSPICIOUS' ? 'MEDIUM' : 'LOW'));
        const riskClass = riskLevel === 'CRITICAL' || riskLevel === 'HIGH' ? 'risk-high' : (riskLevel === 'MEDIUM' ? 'risk-medium' : 'risk-low');
        const riskScoreStr = track.risk_score !== undefined ? `${Math.round(track.risk_score * 100)}%` : `${Math.round(fakeProb * 100)}%`;

        const verdictClass =
            verdict === 'DEEPFAKE' ? 'verdict-deepfake' :
                verdict === 'SUSPICIOUS' ? 'verdict-suspicious' :
                    'verdict-real';

        return `
            <div class="dg-person-card">
                <div class="dg-person-header">
                    <span class="dg-person-id">${pidStr}</span>
                    <span class="dg-person-verdict ${verdictClass}">${verdict}</span>
                </div>
                <div class="dg-person-primary-row">
                    <span class="dg-person-key">RISK ASSESSMENT</span>
                    <span class="dg-person-risk ${riskClass}">${riskLevel} (${riskScoreStr})</span>
                </div>
                <div class="dg-person-metrics-grid">
                    <div class="dg-person-metric">
                        <span class="dg-person-key">CONFIDENCE</span>
                        <span class="dg-person-val">${confStr}</span>
                    </div>
                    <div class="dg-person-metric">
                        <span class="dg-person-key">FAKE PROB</span>
                        <span class="dg-person-val">${fakeProbPct}</span>
                    </div>
                    <div class="dg-person-metric">
                        <span class="dg-person-key">FRAMES</span>
                        <span class="dg-person-val">${track.frame_count || 1}</span>
                    </div>
                </div>
            </div>
        `;
    }).join('');

    panel.style.display = 'block';
}


// ============================================================
// SECURITY ALERT & FORENSIC EVIDENCE HANDLERS
// ============================================================

let evidenceFrames = [];
let lastEvidenceCaptureTime = 0;
let lastEvidenceVerdict = null;

/**
 * Display high-visibility security alert banner with actual data
 */
function updateSecurityAlert(verdict, riskLevel, timestamp, personTracks = null, riskScore = null) {
    const banner = document.getElementById('webcamAlertBanner');
    const icon = document.getElementById('webcamAlertIcon');
    const title = document.getElementById('webcamAlertTitle');
    const text = document.getElementById('webcamAlertText');
    const time = document.getElementById('webcamAlertTime');
    const evidenceBtn = document.getElementById('webcamAlertEvidenceBtn');

    // Update Global Security Status Badge
    const statusBadge = document.getElementById('webcamSecurityStatusBadge');
    const statusText = document.getElementById('webcamSecurityStatusText');
    const statusDot = document.getElementById('webcamSecurityStatusDot');

    const isCritical = riskLevel === 'CRITICAL' || riskLevel === 'HIGH' || verdict === 'DEEPFAKE';
    const isSuspicious = verdict === 'SUSPICIOUS' || riskLevel === 'MEDIUM';

    if (statusBadge && statusText) {
        statusBadge.className = 'webcam-telemetry-badge';
        if (isCritical) {
            statusBadge.classList.add('status-threat');
            statusText.textContent = 'DEEPFAKE DETECTED';
            if (statusDot) statusDot.style.background = '#EF4444';
        } else if (isSuspicious) {
            statusBadge.classList.add('status-suspicious');
            statusText.textContent = 'SUSPICIOUS ACTIVITY';
            if (statusDot) statusDot.style.background = '#F59E0B';
        } else {
            statusBadge.classList.add('status-nominal');
            statusText.textContent = 'SECURITY NOMINAL';
            if (statusDot) statusDot.style.background = '#10B981';
        }
    }

    if (!banner) {
        return;
    }

    banner.className = 'webcam-alert-banner active';

    let personStr = '';
    if (Array.isArray(personTracks) && personTracks.length > 0 && personTracks[0].person_id !== undefined) {
        const pid = personTracks[0].person_id;
        personStr = pid < 10 ? ` · PERSON 0${pid}` : ` · PERSON ${pid}`;
    }

    const scoreStr = typeof riskScore === 'number' ? ` | Score: ${Math.round(riskScore * 100)}%` : '';

    if (isCritical) {
        banner.classList.remove('warning-state');
        banner.classList.add('threat-state');
        if (icon) icon.textContent = '🚨';
        if (title) title.textContent = 'SECURITY ALERT — DEEPFAKE DETECTED';
    } else {
        banner.classList.add('warning-state');
        banner.classList.remove('threat-state');
        if (icon) icon.textContent = '⚠️';
        if (title) title.textContent = 'SECURITY ALERT — SUSPICIOUS ACTIVITY';
    }

    if (text) {
        text.textContent = `Verdict: ${verdict} | Risk: ${riskLevel}${scoreStr}${personStr} | Anomaly logged at ${timestamp}`;
    }

    if (time) {
        time.textContent = timestamp;
    }

    if (evidenceBtn) {
        evidenceBtn.style.display = evidenceFrames.length > 0 ? 'inline-flex' : 'none';
    }
}

/**
 * Hide security alert banner and return to nominal status
 */
function clearSecurityAlert() {
    const banner = document.getElementById('webcamAlertBanner');
    if (banner) {
        banner.className = 'webcam-alert-banner';
    }

    const evidenceBtn = document.getElementById('webcamAlertEvidenceBtn');
    if (evidenceBtn) {
        evidenceBtn.style.display = 'none';
    }

    // Restore Global Security Status Badge if active
    const statusBadge = document.getElementById('webcamSecurityStatusBadge');
    const statusText = document.getElementById('webcamSecurityStatusText');
    const statusDot = document.getElementById('webcamSecurityStatusDot');
    if (statusBadge && statusText) {
        statusBadge.className = 'webcam-telemetry-badge status-nominal';
        statusText.textContent = isDetecting ? 'SECURITY NOMINAL' : 'LIVE DEFENSE SENSOR READY';
        if (statusDot) {
            statusDot.style.background = isDetecting ? '#10B981' : '#71717A';
        }
    }
}

/**
 * Capture and append actual forensic evidence frame with deduplication
 */
function addEvidenceFrame(imageSrc, timestamp, personTracks, verdict, riskLevel, riskScore, reasoning = null) {
    const container = document.getElementById('webcamEvidenceList');
    if (!container || !imageSrc) {
        return;
    }

    // Deduplicate: avoid pushing identical frames every 1.5s unless verdict changed or 6s elapsed
    const now = Date.now();
    const isNewVerdict = verdict !== lastEvidenceVerdict;
    if (!isNewVerdict && (now - lastEvidenceCaptureTime < 6000)) {
        return;
    }
    lastEvidenceCaptureTime = now;
    lastEvidenceVerdict = verdict;

    let pIdText = 'PERSON 01';
    if (Array.isArray(personTracks) && personTracks.length > 0 && personTracks[0].person_id !== undefined) {
        const id = personTracks[0].person_id;
        pIdText = id < 10 ? `PERSON 0${id}` : `PERSON ${id}`;
    }

    const verdictClass =
        verdict === 'DEEPFAKE' ? 'verdict-deepfake' :
            verdict === 'SUSPICIOUS' ? 'verdict-suspicious' :
                'verdict-real';

    const evidence = {
        imageSrc,
        timestamp,
        pIdText,
        verdict,
        verdictClass,
        riskLevel: riskLevel || 'LOW',
        riskScore: typeof riskScore === 'number' ? Math.round(riskScore * 100) : null,
        reasoning: reasoning || null
    };

    evidenceFrames.unshift(evidence);
    if (evidenceFrames.length > 4) {
        evidenceFrames.pop();
    }

    renderEvidenceList();
}

/**
 * Render forensic evidence list
 */
function renderEvidenceList() {
    const container = document.getElementById('webcamEvidenceList');
    if (!container) {
        return;
    }

    const countBadge = document.getElementById('webcamEvidenceCount');

    if (evidenceFrames.length === 0) {
        if (countBadge) countBadge.style.display = 'none';
        container.innerHTML = `
            <div class="evidence-empty-state" id="evidenceEmptyState">
                <div style="font-size: 20px; margin-bottom: 4px;">🛡️</div>
                <div style="font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700; color: var(--dg-text-white); margin-bottom: 2px;">NO EVIDENCE CAPTURED</div>
                <div style="font-size: 11px; color: var(--dg-text-tertiary);">No suspicious evidence frames are currently available.</div>
            </div>
        `;
        return;
    }

    if (countBadge) {
        countBadge.textContent = `${evidenceFrames.length} FRAME${evidenceFrames.length > 1 ? 'S' : ''}`;
        countBadge.style.display = 'inline-block';
    }

    container.innerHTML = evidenceFrames.map((item, idx) => `
        <div class="evidence-frame-box" onclick="openWebcamEvidenceModal(${idx})" title="Click to inspect frame">
            <img src="${item.imageSrc}" class="evidence-thumb" alt="Forensic Frame Snapshot">
            <div class="evidence-meta">
                <div style="display: flex; gap: 8px; align-items: center; justify-content: space-between;">
                    <span class="person-id" style="font-size: 11px;">${item.pIdText}</span>
                    <span class="verdict-label ${item.verdictClass}" style="font-size: 10px; padding: 2px 8px;">${item.verdict}</span>
                </div>
                <div style="font-size: 11px; color: var(--dg-text-secondary); margin-top: 2px;">
                    Risk: <b style="color: var(--dg-text-white);">${item.riskLevel}${item.riskScore !== null ? ` (${item.riskScore}%)` : ''}</b>
                </div>
                <span class="evidence-timestamp">${item.timestamp}</span>
            </div>
        </div>
    `).join('');
}

/**
 * Open enlarged modal viewer for webcam evidence frame
 */
function openWebcamEvidenceModal(idx) {
    const modal = document.getElementById('evidenceModal');
    if (!modal || !evidenceFrames[idx]) return;
    const item = evidenceFrames[idx];

    const img = document.getElementById('modalEvidenceImg');
    const title = document.getElementById('modalEvidenceTitle');
    const meta = document.getElementById('modalEvidenceMeta');
    const reasoningBox = document.getElementById('modalEvidenceReasoning');
    const reasoningText = document.getElementById('modalEvidenceReasoningText');

    if (img) img.src = item.imageSrc;
    if (title) title.textContent = 'DETECTION EVIDENCE';

    if (meta) {
        meta.innerHTML = `
            <div class="dash-modal-meta-item">
                <div class="dash-modal-meta-label">TIMESTAMP</div>
                <div class="dash-modal-meta-value">${item.timestamp}</div>
            </div>
            <div class="dash-modal-meta-item">
                <div class="dash-modal-meta-label">PERSON</div>
                <div class="dash-modal-meta-value">${item.pIdText}</div>
            </div>
            <div class="dash-modal-meta-item">
                <div class="dash-modal-meta-label">VERDICT</div>
                <div class="dash-modal-meta-value" style="color:${item.verdictClass === 'verdict-deepfake' ? '#EF4444' : (item.verdictClass === 'verdict-suspicious' ? '#F59E0B' : '#10B981')}">${item.verdict}</div>
            </div>
            <div class="dash-modal-meta-item">
                <div class="dash-modal-meta-label">RISK LEVEL</div>
                <div class="dash-modal-meta-value" style="color:#EF4444;">${item.riskLevel}${item.riskScore !== null ? ` (${item.riskScore}%)` : ''}</div>
            </div>
            <div class="dash-modal-meta-item">
                <div class="dash-modal-meta-label">CHANNEL</div>
                <div class="dash-modal-meta-value">LIVE CAMERA STREAM</div>
            </div>
        `;
    }

    if (reasoningBox && reasoningText) {
        if (item.reasoning) {
            reasoningText.textContent = item.reasoning;
            reasoningBox.style.display = 'block';
        } else {
            reasoningBox.style.display = 'none';
        }
    }

    modal.style.display = 'flex';
}

function closeEvidenceModal() {
    const modal = document.getElementById('evidenceModal');
    if (modal) modal.style.display = 'none';
}

document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeEvidenceModal();
});

/**
 * Reset evidence list
 */
function clearEvidence() {
    evidenceFrames = [];
    lastEvidenceCaptureTime = 0;
    lastEvidenceVerdict = null;
    renderEvidenceList();
    closeEvidenceModal();
}

window.updateVerdictPanel = updateVerdictPanel;
window.updateRiskPanel = updateRiskPanel;
window.updateTemporalPanel = updateTemporalPanel;
window.updatePersonTrackingPanel = updatePersonTrackingPanel;
window.updateSecurityAlert = updateSecurityAlert;
window.clearSecurityAlert = clearSecurityAlert;
window.addEvidenceFrame = addEvidenceFrame;
window.renderEvidenceList = renderEvidenceList;
window.openWebcamEvidenceModal = openWebcamEvidenceModal;
window.closeEvidenceModal = closeEvidenceModal;
window.clearEvidence = clearEvidence;

