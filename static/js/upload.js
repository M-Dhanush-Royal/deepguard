/**
 * ==========================================================================
 * DeepGuard — Video Analysis Workspace Logic (/upload)
 * 
 * Strict DeepGuard Cybersecurity Specification:
 * - Workflow: Select Video -> Preview & Staged State -> Analyze -> Results -> Evidence
 * - Zero fake progress intervals or simulated percentages.
 * - Displays only real metrics returned by the backend.
 * - Multi-person results only rendered if multiple actual face targets exist.
 * - Evidence frame rendered only if present; clean empty state otherwise.
 * - Compatible with existing backend /api/upload-video and buzzer dispatcher.
 * ==========================================================================
 */

(function () {
    "use strict";

    // ------------------------------------------------------------
    // CONFIGURATION & CONSTRAINTS
    // ------------------------------------------------------------
    const MAX_FILE_SIZE = 100 * 1024 * 1024; // 100 MB
    const ALLOWED_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".webm"];
    const ALLOWED_MIME_TYPES = [
        "video/mp4",
        "video/avi",
        "video/x-msvideo",
        "video/quicktime",
        "video/x-matroska",
        "video/webm",
        "application/octet-stream"
    ];

    let uploadInProgress = false;
    let currentXHR = null;
    let currentStagedFile = null;
    let previewObjectURL = null;

    // ------------------------------------------------------------
    // DOM CACHE HELPER
    // ------------------------------------------------------------
    function el(id) {
        return document.getElementById(id);
    }

    function escapeHtml(value) {
        const div = document.createElement("div");
        div.textContent = value == null ? "" : String(value);
        return div.innerHTML;
    }

    function normalizeProbability(value) {
        let number = Number(value);
        if (!Number.isFinite(number)) return 0;
        if (number > 1) number = number / 100;
        return Math.min(1, Math.max(0, number));
    }

    function formatPercent(value) {
        const prob = normalizeProbability(value);
        return `${(prob * 100).toFixed(1)}%`;
    }

    function formatBytes(bytes) {
        if (!bytes || bytes <= 0) return "0 Bytes";
        const k = 1024;
        const sizes = ["Bytes", "KB", "MB", "GB"];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + " " + sizes[i];
    }

    function showAlert(message, type = "info", duration = 4000) {
        if (typeof window.showAlert === "function") {
            window.showAlert(message, type, duration);
            return;
        }
        console.log(`[DeepGuard ${type}] ${message}`);
    }

    // ------------------------------------------------------------
    // DOM ELEMENTS
    // ------------------------------------------------------------
    function getElements() {
        return {
            uploadZone: el("uploadZone"),
            fileInput: el("fileInput"),
            stagedFileBox: el("stagedFileBox"),
            stagedFileName: el("stagedFileName"),
            stagedFileSize: el("stagedFileSize"),
            previewContainer: el("previewContainer"),
            videoPreview: el("videoPreview"),
            analyzeBtn: el("analyzeBtn"),
            changeVideoBtn: el("changeVideoBtn"),

            progressContainer: el("progressContainer"),
            progressStatus: el("progressStatus"),
            progressLabel: el("progressLabel"),
            progressFile: el("progressFile"),

            resultsPanel: el("resultsPanel"),
            verdictBanner: el("verdictBanner"),
            verdictLabel: el("verdictLabel"),
            verdictDetail: el("verdictDetail"),

            resConfidence: el("resConfidence"),
            resProbability: el("resProbability"),
            resFrames: el("resFrames"),
            resFaces: el("resFaces"),
            temporalRiskSection: el("temporalRiskSection"),
            resTemporalCard: el("resTemporalCard"),
            resTemporal: el("resTemporal"),
            resTemporalBar: el("resTemporalBar"),
            resFlipRate: el("resFlipRate"),
            resProbVariance: el("resProbVariance"),
            resSamples: el("resSamples"),
            resRiskCard: el("resRiskCard"),
            resRiskBadge: el("resRiskBadge"),
            resRiskScore: el("resRiskScore"),
            resRiskBar: el("resRiskBar"),
            resRisk: el("resRisk"),

            multiPersonBox: el("multiPersonBox"),
            personResultsGrid: el("personResultsGrid"),

            evidenceSection: el("evidenceSection"),
            evidenceCountBadge: el("evidenceCountBadge"),
            evidenceFrameContainer: el("evidenceFrameContainer"),
            evidenceImg: el("evidenceImg"),
            evidenceImgStage: el("evidenceImgStage"),
            evidenceThumbsStrip: el("evidenceThumbsStrip"),
            evidenceVerdictBadge: el("evidenceVerdictBadge"),
            evidenceMeta: el("evidenceMeta"),
            evidenceReasoningBox: el("evidenceReasoningBox"),
            evidenceReasoningText: el("evidenceReasoningText"),
            evidenceEmpty: el("evidenceEmpty"),

            evidenceModal: el("evidenceModal"),
            modalEvidenceTitle: el("modalEvidenceTitle"),
            modalEvidenceImg: el("modalEvidenceImg"),
            modalEvidenceMeta: el("modalEvidenceMeta"),
            modalEvidenceReasoning: el("modalEvidenceReasoning"),
            modalEvidenceReasoningText: el("modalEvidenceReasoningText"),

            frameResultsCard: el("frameResultsCard"),
            frameResults: el("frameResults"),
            analyzeAnotherBtn: el("analyzeAnotherBtn")
        };
    }

    // ------------------------------------------------------------
    // FILE VALIDATION
    // ------------------------------------------------------------
    function validateFile(file) {
        if (!file) {
            return { valid: false, message: "Please select a video file." };
        }

        const fileName = String(file.name || "");
        const dotIndex = fileName.lastIndexOf(".");
        const extension = dotIndex >= 0 ? fileName.substring(dotIndex).toLowerCase() : "";
        const extensionAllowed = ALLOWED_EXTENSIONS.includes(extension);

        const mime = String(file.type || "").toLowerCase();
        const mimeAllowed = ALLOWED_MIME_TYPES.includes(mime);

        if (!extensionAllowed && !mimeAllowed) {
            return {
                valid: false,
                message: "Invalid file format. Supported: MP4, AVI, MOV, MKV, or WebM."
            };
        }

        if (Number(file.size) > MAX_FILE_SIZE) {
            return { valid: false, message: "File exceeds 100 MB limit." };
        }

        if (Number(file.size) <= 0) {
            return { valid: false, message: "The selected file is empty." };
        }

        return { valid: true, extension, mime };
    }

    // ------------------------------------------------------------
    // INITIALIZATION & EVENT BINDINGS
    // ------------------------------------------------------------
    function initUpload() {
        const elements = getElements();
        if (!elements.uploadZone || !elements.fileInput) return;

        // Prevent duplicate listener binding
        if (elements.uploadZone.dataset.deepguardInitialized === "true") return;
        elements.uploadZone.dataset.deepguardInitialized = "true";

        // Click zone to open file picker
        elements.uploadZone.addEventListener("click", function (e) {
            if (e.target === elements.fileInput || uploadInProgress) return;
            elements.fileInput.click();
        });

        // Keydown support
        elements.uploadZone.addEventListener("keydown", function (e) {
            if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                elements.fileInput.click();
            }
        });

        // Drag & Drop
        elements.uploadZone.addEventListener("dragover", function (e) {
            e.preventDefault();
            e.stopPropagation();
            if (!uploadInProgress) {
                elements.uploadZone.classList.add("dragover");
                if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
            }
        });

        elements.uploadZone.addEventListener("dragleave", function (e) {
            e.preventDefault();
            elements.uploadZone.classList.remove("dragover");
        });

        elements.uploadZone.addEventListener("drop", function (e) {
            e.preventDefault();
            e.stopPropagation();
            elements.uploadZone.classList.remove("dragover");
            if (uploadInProgress) return;

            const files = e.dataTransfer && e.dataTransfer.files;
            if (files && files.length > 0) {
                stageFile(files[0]);
            }
        });

        // File Input change
        elements.fileInput.addEventListener("change", function (e) {
            if (uploadInProgress) return;
            const files = e.target.files;
            if (files && files.length > 0) {
                stageFile(files[0]);
            }
        });

        // Analyze Button
        if (elements.analyzeBtn) {
            elements.analyzeBtn.addEventListener("click", function () {
                if (currentStagedFile && !uploadInProgress) {
                    uploadAndAnalyze(currentStagedFile);
                }
            });
        }

        // Change Video Button
        if (elements.changeVideoBtn) {
            elements.changeVideoBtn.addEventListener("click", function () {
                if (uploadInProgress) return;
                resetStaging();
                elements.fileInput.click();
            });
        }

        // Analyze Another Video Button
        if (elements.analyzeAnotherBtn) {
            elements.analyzeAnotherBtn.addEventListener("click", function (e) {
                e.preventDefault();
                resetAll();
                setTimeout(() => {
                    const elems = getElements();
                    if (elems.fileInput) elems.fileInput.click();
                }, 100);
            });
        }
    }

    // ------------------------------------------------------------
    // STAGE SELECTED FILE & VIDEO PREVIEW
    // ------------------------------------------------------------
    function stageFile(file) {
        const validation = validateFile(file);
        if (!validation.valid) {
            showAlert(validation.message, "danger", 5000);
            return;
        }

        currentStagedFile = file;
        const elements = getElements();

        // Populate staged card
        if (elements.stagedFileName) elements.stagedFileName.textContent = file.name;
        if (elements.stagedFileSize) elements.stagedFileSize.textContent = `${formatBytes(file.size)} • ${file.type || "video"}`;

        // Create local preview
        if (previewObjectURL) {
            URL.revokeObjectURL(previewObjectURL);
            previewObjectURL = null;
        }

        try {
            previewObjectURL = URL.createObjectURL(file);
            if (elements.videoPreview) {
                elements.videoPreview.src = previewObjectURL;
                elements.videoPreview.load();
            }
            if (elements.previewContainer) elements.previewContainer.style.display = "flex";
        } catch (err) {
            console.warn("Could not create object URL preview:", err);
            if (elements.previewContainer) elements.previewContainer.style.display = "none";
        }

        if (elements.uploadZone) elements.uploadZone.style.display = "none";
        if (elements.stagedFileBox) elements.stagedFileBox.style.display = "block";
        if (elements.resultsPanel) elements.resultsPanel.style.display = "none";
        if (elements.progressContainer) elements.progressContainer.style.display = "none";
    }

    function resetStaging() {
        currentStagedFile = null;
        if (previewObjectURL) {
            URL.revokeObjectURL(previewObjectURL);
            previewObjectURL = null;
        }

        const elements = getElements();
        if (elements.videoPreview) {
            elements.videoPreview.pause();
            elements.videoPreview.removeAttribute("src");
            elements.videoPreview.load();
        }
        if (elements.previewContainer) elements.previewContainer.style.display = "none";
        if (elements.stagedFileBox) elements.stagedFileBox.style.display = "none";
        if (elements.uploadZone) elements.uploadZone.style.display = "block";
        if (elements.fileInput) elements.fileInput.value = "";
    }

    function resetAll() {
        if (currentXHR && currentXHR.readyState !== XMLHttpRequest.DONE) {
            try { currentXHR.abort(); } catch (_) {}
        }
        currentXHR = null;
        uploadInProgress = false;

        resetStaging();

        const elements = getElements();
        if (elements.progressContainer) elements.progressContainer.style.display = "none";
        if (elements.resultsPanel) elements.resultsPanel.style.display = "none";
        if (elements.temporalRiskSection) elements.temporalRiskSection.style.display = "none";
        if (elements.frameResults) elements.frameResults.innerHTML = "";
        if (elements.frameResultsCard) elements.frameResultsCard.style.display = "none";
        if (elements.multiPersonBox) elements.multiPersonBox.style.display = "none";
        if (elements.personResultsGrid) elements.personResultsGrid.innerHTML = "";
        if (elements.evidenceFrameContainer) elements.evidenceFrameContainer.style.display = "none";
        if (elements.evidenceCountBadge) elements.evidenceCountBadge.style.display = "none";
        if (elements.evidenceThumbsStrip) {
            elements.evidenceThumbsStrip.style.display = "none";
            elements.evidenceThumbsStrip.innerHTML = "";
        }
        if (elements.evidenceReasoningBox) elements.evidenceReasoningBox.style.display = "none";
        if (elements.evidenceEmpty) elements.evidenceEmpty.style.display = "block";
        if (elements.evidenceModal) elements.evidenceModal.style.display = "none";

        if (elements.uploadZone) {
            elements.uploadZone.scrollIntoView({ behavior: "smooth", block: "center" });
        }
    }

    // ------------------------------------------------------------
    // UPLOAD & ANALYSIS EXECUTION
    // ------------------------------------------------------------
    async function uploadAndAnalyze(file) {
        if (uploadInProgress || !file) return;
        uploadInProgress = true;

        const elements = getElements();

        // Transition to processing state
        if (elements.stagedFileBox) elements.stagedFileBox.style.display = "none";
        if (elements.progressContainer) elements.progressContainer.style.display = "block";
        if (elements.progressFile) elements.progressFile.textContent = file.name;
        if (elements.progressStatus) elements.progressStatus.textContent = "UPLOADING VIDEO";
        if (elements.progressLabel) elements.progressLabel.textContent = "Transferring payload to DeepGuard forensic engine...";

        const formData = new FormData();
        formData.append("video", file);

        try {
            const result = await sendUploadRequest(formData);
            displayResults(result);
        } catch (error) {
            console.error("DeepGuard upload error:", error);
            showAlert(error.message || "Video analysis failed.", "danger", 6000);
            if (elements.progressContainer) elements.progressContainer.style.display = "none";
            if (elements.stagedFileBox) elements.stagedFileBox.style.display = "block";
        } finally {
            uploadInProgress = false;
            currentXHR = null;
        }
    }

    function sendUploadRequest(formData) {
        return new Promise((resolve, reject) => {
            const xhr = new XMLHttpRequest();
            currentXHR = xhr;

            // Upload progress (actual bytes transferred)
            xhr.upload.addEventListener("progress", function (e) {
                if (!e.lengthComputable) return;
                const percent = Math.round((e.loaded / e.total) * 100);
                const elements = getElements();
                if (elements.progressLabel) {
                    if (percent < 100) {
                        elements.progressLabel.textContent = `Uploading payload (${percent}%)...`;
                    } else {
                        if (elements.progressStatus) elements.progressStatus.textContent = "ANALYZING FRAMES";
                        elements.progressLabel.textContent = "DeepGuard neural engine is analyzing extracted frames...";
                    }
                }
            });

            xhr.addEventListener("load", function () {
                const status = xhr.status;
                const responseText = xhr.responseText || "";

                if (status >= 200 && status < 300) {
                    let data;
                    try {
                        data = JSON.parse(responseText);
                    } catch (parseErr) {
                        reject(new Error("Server returned an invalid JSON response."));
                        return;
                    }
                    resolve(data);
                    return;
                }

                let message = `Server error (${status}).`;
                try {
                    const errorData = JSON.parse(responseText);
                    message = errorData.error || errorData.message || message;
                } catch (_) {
                    if (responseText) message = responseText.substring(0, 250);
                }
                reject(new Error(message));
            });

            xhr.addEventListener("error", function () {
                reject(new Error("Network error. Could not connect to the DeepGuard server."));
            });

            xhr.addEventListener("abort", function () {
                reject(new Error("Video upload was cancelled."));
            });

            xhr.timeout = 15 * 60 * 1000;
            xhr.addEventListener("timeout", function () {
                reject(new Error("Video analysis timed out. The video file may be too large."));
            });

            xhr.open("POST", "/api/upload-video", true);
            xhr.setRequestHeader("Accept", "application/json");
            xhr.send(formData);
        });
    }

    // ------------------------------------------------------------
    // DISPLAY RESULTS
    // ------------------------------------------------------------
    function displayResults(data) {
        const elements = getElements();
        if (!data) {
            showAlert("No analysis result was returned.", "danger", 5000);
            resetAll();
            return;
        }

        if (String(data.status || "").toLowerCase() === "error") {
            showAlert(data.message || data.error || "Video analysis failed.", "danger", 6000);
            resetAll();
            return;
        }

        // Insufficient evidence: show results panel with warning banner
        if (String(data.status || "").toLowerCase() === "insufficient_evidence") {
            if (elements.progressContainer) elements.progressContainer.style.display = "none";
            if (elements.resultsPanel) elements.resultsPanel.style.display = "block";
            if (elements.verdictBanner) elements.verdictBanner.className = "verdict-banner-box verdict-state-unknown";
            if (elements.verdictLabel) elements.verdictLabel.textContent = "INSUFFICIENT EVIDENCE";
            if (elements.verdictDetail) {
                elements.verdictDetail.textContent = data.verdict_reasoning ||
                    data.message ||
                    "Not enough face samples found in the video. Try a longer clip or one with a clearly visible face.";
            }
            const facesFound = Number(data.faces_detected ?? 0);
            const totalF = Number(data.total_frames ?? 0);
            if (elements.resFrames) elements.resFrames.textContent = totalF;
            if (elements.resFaces) elements.resFaces.textContent = facesFound;
            showAlert(
                data.message || "Insufficient evidence: please upload a longer video with a clearly visible face.",
                "warning",
                7000
            );
            if (elements.resultsPanel) elements.resultsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
            return;
        }

        // Hide processing, reveal results
        if (elements.progressContainer) elements.progressContainer.style.display = "none";
        if (elements.resultsPanel) elements.resultsPanel.style.display = "block";

        // 1. Verdict Banner
        let verdict = String(data.verdict || "UNKNOWN").toUpperCase();
        const fakeProbability = normalizeProbability(data.overall_fake_probability);

        // Trust the backend verdict exactly — the backend confidence gate and
        // multi-signal verdict engine already account for fake_probability.
        // Do NOT override the verdict here; doing so defeats the backend logic.

        const isFake = verdict === "FAKE" || verdict === "DEEPFAKE";
        const isSuspicious = verdict === "SUSPICIOUS";
        const isReal = verdict === "REAL";

        if (elements.verdictBanner) {
            elements.verdictBanner.className = "verdict-banner-box " + (
                isFake ? "verdict-state-fake" :
                isSuspicious ? "verdict-state-suspicious" :
                isReal ? "verdict-state-real" : "verdict-state-unknown"
            );
        }

        if (elements.verdictLabel) {
            elements.verdictLabel.textContent = isFake ? "DEEPFAKE" : verdict;
        }

        if (elements.verdictDetail) {
            elements.verdictDetail.textContent = data.verdict_reasoning
                ? `Fake Probability: ${formatPercent(fakeProbability)} — ${data.verdict_reasoning}`
                : `Overall Fake Probability: ${formatPercent(fakeProbability)} | Detection Engine Active`;
        }

        // 2. Analysis Details
        const overallConf = normalizeProbability(data.overall_confidence ?? (1 - fakeProbability));
        if (elements.resConfidence) elements.resConfidence.textContent = formatPercent(overallConf);
        if (elements.resProbability) elements.resProbability.textContent = formatPercent(fakeProbability);

        const totalFrames = Number(data.analyzed_frames ?? data.total_frames ?? 0);
        if (elements.resFrames) elements.resFrames.textContent = totalFrames;

        // v2 pipeline: show unique tracked persons alongside raw face detections
        const facesDetected = Number(data.faces_detected ?? 0);
        const uniquePersons = Number(data.detection_info?.unique_tracked_persons ?? 0);
        if (elements.resFaces) {
            if (uniquePersons > 0 && uniquePersons !== facesDetected) {
                elements.resFaces.textContent = `${facesDetected} (${uniquePersons} persons)`;
            } else {
                elements.resFaces.textContent = facesDetected;
            }
        }

        // v2: detection info banner (face detector used, frames, time)
        const detInfoRow = el("detectionInfoRow");
        const detInfoText = el("detInfoText");
        if (detInfoRow && detInfoText && data.detection_info) {
            const di = data.detection_info;
            const parts = [];
            if (di.face_detector) parts.push(`Detector: ${String(di.face_detector).toUpperCase()}`);
            if (data.model_info && data.model_info.ftcn_demo_mode === false) parts.push("FTCN 3D-ResNet active");
            if (di.frames_sampled) parts.push(`${di.frames_sampled} frames sampled`);
            if (di.face_coverage_pct != null) parts.push(`${di.face_coverage_pct}% face coverage`);
            if (data.processing_time_seconds != null) parts.push(`${data.processing_time_seconds}s`);
            if (data.pipeline_version) parts.push(`Pipeline ${data.pipeline_version}`);
            if (parts.length > 0) {
                detInfoText.textContent = parts.join("  \u2022  ");
                detInfoRow.style.display = "block";
            }
        }

        // Temporal Consistency & Risk Assessment Presentation (Render actual values if present)
        const hasTemporal = typeof data.temporal_consistency === "number";
        const hasRisk = Boolean(data.risk_level || typeof data.risk_score === "number");

        if (elements.temporalRiskSection) {
            elements.temporalRiskSection.style.display = (hasTemporal || hasRisk) ? "grid" : "none";
        }

        if (hasTemporal) {
            if (elements.resTemporalCard) elements.resTemporalCard.style.display = "flex";
            const tempPct = data.temporal_consistency * 100;
            if (elements.resTemporal) elements.resTemporal.textContent = `${tempPct.toFixed(1)}%`;
            if (elements.resTemporalBar) {
                elements.resTemporalBar.style.width = `${Math.min(100, Math.max(0, tempPct)).toFixed(0)}%`;
                elements.resTemporalBar.style.backgroundColor =
                    tempPct >= 85 ? "#10B981" :
                    tempPct >= 50 ? "#F59E0B" :
                                    "#EF4444";
            }
            // Read from v2 temporal_info first, fall back to legacy temporal_metrics
            const ti = data.temporal_info || data.temporal_metrics || {};
            if (elements.resFlipRate) {
                const flipRate = ti.label_flip_rate ?? ti.flip_rate;
                elements.resFlipRate.textContent = typeof flipRate === "number"
                    ? `${(flipRate * 100).toFixed(1)}%` : "—";
            }
            if (elements.resProbVariance) {
                const variance = ti.prediction_variance ?? ti.probability_variance;
                elements.resProbVariance.textContent = typeof variance === "number"
                    ? variance.toFixed(4) : "—";
            }
            if (elements.resSamples) {
                const samples = ti.temporal_samples ?? ti.sample_count;
                elements.resSamples.textContent = samples !== undefined ? samples : "—";
            }
        } else {
            if (elements.resTemporalCard) elements.resTemporalCard.style.display = "none";
        }

        if (hasRisk) {
            if (elements.resRiskCard) elements.resRiskCard.style.display = "flex";
            const riskLevel = String(data.risk_level || "LOW").toUpperCase();
            if (elements.resRiskBadge) {
                elements.resRiskBadge.textContent = riskLevel;
                elements.resRiskBadge.className = `risk-level-badge risk-${riskLevel.toLowerCase()}`;
            }
            const riskScoreNum = typeof data.risk_score === "number" ? Math.round(data.risk_score * 100) : null;
            if (elements.resRiskScore) {
                elements.resRiskScore.textContent = riskScoreNum !== null ? `${riskScoreNum}%` : "—";
            }
            if (elements.resRiskBar) {
                elements.resRiskBar.style.width = riskScoreNum !== null ? `${Math.min(100, Math.max(0, riskScoreNum))}%` : "0%";
                elements.resRiskBar.style.backgroundColor =
                    (riskLevel === "CRITICAL" || riskLevel === "HIGH") ? "#EF4444" :
                    (riskLevel === "MEDIUM")   ? "#F59E0B" :
                                                 "#10B981";
            }
            if (elements.resRisk) {
                elements.resRisk.textContent = `${riskLevel}${riskScoreNum !== null ? ` (${riskScoreNum}%)` : ""}`;
            }
        } else {
            if (elements.resRiskCard) elements.resRiskCard.style.display = "none";
        }

        // 3. Multi-Person Results (Only render if genuine person data or multiple face tracks exist)
        renderMultiPersonResults(data);

        // 4. Detection Evidence
        renderEvidence(data);

        // 5. Frame-by-Frame Forensic Audit Table
        renderFrameResults(data.results, data.per_person_results);

        // 6. Security Buzzer Alarm Integration
        if (window.DeepGuardBuzzer) {
            DeepGuardBuzzer.handleDetectionResult({
                verdict: verdict,
                risk_level: data.risk_level || (isFake ? "HIGH" : isSuspicious ? "MEDIUM" : "LOW"),
                fake_probability: fakeProbability
            });
        }

        // Notification
        if (typeof window.showSecurityAlert === "function") {
            window.showSecurityAlert({
                verdict: verdict,
                risk_level: data.risk_level || (isFake ? "HIGH" : isSuspicious ? "MEDIUM" : "LOW"),
                risk_score: fakeProbability,
                message: isFake
                    ? "DEEPFAKE CONTENT DETECTED in uploaded video!"
                    : isSuspicious
                        ? "Video exhibits suspicious patterns. Manual review recommended."
                        : "Video authenticated. No deepfake anomalies detected.",
                timestamp: new Date().toLocaleTimeString()
            }, 5000);
        } else {
            if (isFake) {
                showAlert("DEEPFAKE CONTENT DETECTED in uploaded video!", "danger", 5000);
            } else if (isSuspicious) {
                showAlert("Video exhibits suspicious patterns. Manual review recommended.", "warning", 5000);
            } else if (isReal) {
                showAlert("Video authenticated. No deepfake anomalies detected.", "success", 4000);
            }
        }

        // Smooth scroll to results
        if (elements.resultsPanel) {
            elements.resultsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
        }
    }

    // ------------------------------------------------------------
    // RENDER MULTI-PERSON RESULTS
    // ------------------------------------------------------------
    function renderPersonCardHtml(p) {
        return `
            <div class="dg-person-card">
                <div class="dg-person-header">
                    <span class="dg-person-id">${escapeHtml(p.personId)}</span>
                    <span class="dg-person-verdict ${p.verdictClass}">${escapeHtml(p.pVerdict)}</span>
                </div>
                <div class="dg-person-primary-row">
                    <span class="dg-person-key">RISK ASSESSMENT</span>
                    <span class="dg-person-risk ${p.riskClass}">${escapeHtml(p.pRisk)}${p.pRiskScore ? ` (${p.pRiskScore})` : ''}</span>
                </div>
                <div class="dg-person-metrics-grid">
                    <div class="dg-person-metric">
                        <span class="dg-person-key">CONFIDENCE</span>
                        <span class="dg-person-val">${p.pConf || '—'}</span>
                    </div>
                    <div class="dg-person-metric">
                        <span class="dg-person-key">FAKE PROB</span>
                        <span class="dg-person-val">${p.pFakeProb || '—'}</span>
                    </div>
                    <div class="dg-person-metric">
                        <span class="dg-person-key">FRAMES</span>
                        <span class="dg-person-val">${p.pFrames !== null ? p.pFrames : '—'}</span>
                    </div>
                    ${p.pFtcn ? `
                    <div class="dg-person-metric">
                        <span class="dg-person-key">FTCN 3D SCORE</span>
                        <span class="dg-person-val">${escapeHtml(p.pFtcn)}</span>
                    </div>` : ''}
                </div>
            </div>
        `;
    }

    function renderMultiPersonResults(data) {
        const elements = getElements();
        if (!elements.multiPersonBox || !elements.personResultsGrid) return;

        // 1. v2 pipeline: per_person_results (primary source — real tracked identities)
        if (Array.isArray(data.per_person_results) && data.per_person_results.length > 0) {
            elements.personResultsGrid.innerHTML = data.per_person_results.map((p, idx) => {
                const rawId = p.person_id ?? (idx + 1);
                const personId = typeof rawId === 'number' ? (rawId < 10 ? `PERSON 0${rawId}` : `PERSON ${rawId}`) : String(rawId);
                const rawVerdict = String(p.verdict || "SUSPICIOUS").toUpperCase();
                const pVerdict = (rawVerdict === "FAKE") ? "DEEPFAKE" : rawVerdict;
                const pFakeProbRaw = p.mean_fake_probability ?? p.fake_probability;
                const pFakeProb = pFakeProbRaw != null ? formatPercent(pFakeProbRaw) : null;
                // Stability displayed instead of legacy confidence
                const stability = p.temporal_stability != null ? `${(p.temporal_stability * 100).toFixed(0)}%` : null;
                const pRisk = pVerdict === "DEEPFAKE" ? "HIGH" : (pVerdict === "SUSPICIOUS" ? "MEDIUM" : "LOW");
                const pRiskScore = pFakeProbRaw != null ? `${Math.round(pFakeProbRaw * 100)}%` : null;
                const pFrames = p.n_frames ?? p.temporal_evidence_samples ?? null;
                let pFtcn = null;
                if (p.ftcn_result && !p.ftcn_result.demo_mode && p.ftcn_result.fake_probability != null) {
                    pFtcn = `${formatPercent(p.ftcn_result.fake_probability)} (${p.ftcn_result.label || 'FTCN'})`;
                }
                const verdictClass = pVerdict === "DEEPFAKE" ? "verdict-deepfake" : (pVerdict === "SUSPICIOUS" ? "verdict-suspicious" : "verdict-real");
                const riskClass = pRisk === "HIGH" ? "risk-high" : (pRisk === "MEDIUM" ? "risk-medium" : "risk-low");
                return renderPersonCardHtml({
                    personId,
                    pVerdict,
                    verdictClass,
                    pRisk,
                    pRiskScore,
                    riskClass,
                    pConf: stability,
                    pFakeProb,
                    pFrames,
                    pFtcn
                });
            }).join("");
            elements.multiPersonBox.style.display = "block";
            return;
        }

        // 2. Legacy v1: persons or person_tracks array
        const personList = Array.isArray(data.persons) && data.persons.length > 0
            ? data.persons
            : (Array.isArray(data.person_tracks) && data.person_tracks.length > 0 ? data.person_tracks : null);

        if (personList) {
            elements.personResultsGrid.innerHTML = personList.map((p, idx) => {
                const rawId = p.person_id ?? p.id ?? (idx + 1);
                const personId = typeof rawId === 'number' ? (rawId < 10 ? `PERSON 0${rawId}` : `PERSON ${rawId}`) : String(rawId);
                const rawVerdict = String(p.verdict || (p.running_fake_probability !== undefined ? (p.running_fake_probability >= 0.40 ? "DEEPFAKE" : p.running_fake_probability >= 0.10 ? "SUSPICIOUS" : "REAL") : "REAL")).toUpperCase();
                const pVerdict = (rawVerdict === "FAKE") ? "DEEPFAKE" : rawVerdict;
                const pConf = p.confidence !== undefined && p.confidence !== null ? formatPercent(p.confidence) : null;
                const fakeProbVal = p.running_fake_probability !== undefined ? p.running_fake_probability : p.fake_probability;
                const pFakeProb = fakeProbVal !== undefined && fakeProbVal !== null ? formatPercent(fakeProbVal) : null;
                const pRisk = p.risk_level ? String(p.risk_level).toUpperCase() : (pVerdict === "DEEPFAKE" || pVerdict === "FAKE" ? "HIGH" : (pVerdict === "SUSPICIOUS" ? "MEDIUM" : "LOW"));
                const pRiskScore = p.risk_score !== undefined && p.risk_score !== null ? `${Math.round(p.risk_score * 100)}%` : (pFakeProb ? pFakeProb : null);
                const pFrames = p.frame_count ?? p.frames_analyzed ?? null;
                const verdictClass = pVerdict === "DEEPFAKE" || pVerdict === "FAKE" ? "verdict-deepfake" : (pVerdict === "SUSPICIOUS" ? "verdict-suspicious" : "verdict-real");
                const riskClass = pRisk === "CRITICAL" || pRisk === "HIGH" ? "risk-high" : (pRisk === "MEDIUM" ? "risk-medium" : "risk-low");
                return renderPersonCardHtml({ personId, pVerdict, verdictClass, pRisk, pRiskScore, riskClass, pConf, pFakeProb, pFrames });
            }).join("");
            elements.multiPersonBox.style.display = "block";
            return;
        }

        // 2. Alternatively check if actual results array has face targets (Stage 2/3 face_index results)
        if (Array.isArray(data.results) && data.results.length > 0) {
            const faceIndices = [...new Set(data.results.map(r => Number(r.face_index ?? 0)))].sort((a,b) => a - b);
            elements.personResultsGrid.innerHTML = faceIndices.map(fIdx => {
                const faceResults = data.results.filter(r => Number(r.face_index ?? 0) === fIdx);
                const avgProb = faceResults.reduce((acc, cur) => acc + normalizeProbability(cur.fake_probability), 0) / faceResults.length;
                const avgConf = faceResults.reduce((acc, cur) => acc + normalizeProbability(cur.confidence ?? (1 - cur.fake_probability)), 0) / faceResults.length;
                const fVerdict = avgProb >= 0.40 ? "DEEPFAKE" : (avgProb >= 0.10 ? "SUSPICIOUS" : "REAL");
                const verdictClass = fVerdict === "DEEPFAKE" ? "verdict-deepfake" : (fVerdict === "SUSPICIOUS" ? "verdict-suspicious" : "verdict-real");
                const fRisk = fVerdict === "DEEPFAKE" ? "HIGH" : (fVerdict === "SUSPICIOUS" ? "MEDIUM" : "LOW");
                const riskClass = fRisk === "HIGH" ? "risk-high" : (fRisk === "MEDIUM" ? "risk-medium" : "risk-low");
                const personId = fIdx + 1 < 10 ? `PERSON 0${fIdx + 1}` : `PERSON ${fIdx + 1}`;

                return renderPersonCardHtml({
                    personId,
                    pVerdict: fVerdict,
                    verdictClass,
                    pRisk: fRisk,
                    pRiskScore: `${Math.round(avgProb * 100)}%`,
                    riskClass,
                    pConf: formatPercent(avgConf),
                    pFakeProb: formatPercent(avgProb),
                    pFrames: faceResults.length
                });
            }).join("");
            elements.multiPersonBox.style.display = "block";
            return;
        }

        // 3. 0 people state
        if (data.faces_detected === 0 || (Array.isArray(data.results) && data.results.length === 0)) {
            elements.personResultsGrid.innerHTML = `
                <div class="dg-person-empty">
                    <span>👤</span> NO FACE DETECTED
                </div>
            `;
            elements.multiPersonBox.style.display = "block";
            return;
        }

        // Otherwise keep hidden — DO NOT fabricate people
        elements.multiPersonBox.style.display = "none";
        elements.personResultsGrid.innerHTML = "";
    }

    // ------------------------------------------------------------
    // RENDER EVIDENCE FRAME & FORENSICS
    // ------------------------------------------------------------
    let activeEvidenceList = [];
    let currentEvidenceIdx = 0;
    let currentEvidenceData = null;

    function renderEvidenceMetaItem(label, value, isFullWidth = false, color = null) {
        if (value === undefined || value === null || value === "") return "";
        const style = color ? ` style="color: ${color};"` : "";
        return `
            <div class="evidence-meta-item${isFullWidth ? ' full-width' : ''}">
                <span class="evidence-meta-label">${escapeHtml(label)}</span>
                <span class="evidence-meta-value"${style}>${escapeHtml(String(value))}</span>
            </div>
        `;
    }

    function displayEvidenceItem(idx) {
        const elements = getElements();
        if (!elements.evidenceImg || !activeEvidenceList || activeEvidenceList.length === 0) return;
        currentEvidenceIdx = Math.max(0, Math.min(idx, activeEvidenceList.length - 1));
        const item = activeEvidenceList[currentEvidenceIdx];
        const data = currentEvidenceData || {};

        // 1. Evidence image
        elements.evidenceImg.src = item.imageSrc || item.thumbnail;

        // 2. Verdict Badge
        const verdict = String(item.verdict || data.verdict || "DEEPFAKE").toUpperCase();
        const verdictClass = verdict === "DEEPFAKE" || verdict === "FAKE" ? "verdict-deepfake" : (verdict === "SUSPICIOUS" ? "verdict-suspicious" : "verdict-real");
        if (elements.evidenceVerdictBadge) {
            elements.evidenceVerdictBadge.textContent = verdict;
            elements.evidenceVerdictBadge.className = `verdict-label ${verdictClass}`;
        }

        // 3. Metadata Grid (WHAT WAS DETECTED -> WHERE/WHO -> WHEN -> VERDICT -> RISK -> VISUAL EVIDENCE)
        if (elements.evidenceMeta) {
            let metaHtml = "";

            // WHEN: Timestamp
            const ts = item.timestamp || (typeof item.timestamp_seconds === "number" ? `+${item.timestamp_seconds.toFixed(2)}s` : data.timestamp);
            if (ts) metaHtml += renderEvidenceMetaItem("TIMESTAMP", ts);

            // WHERE/WHO: Person
            if (item.person_id || item.person || data.person_id) {
                const rawPid = item.person_id ?? item.person ?? data.person_id;
                const pidStr = typeof rawPid === "number" ? (rawPid < 10 ? `PERSON 0${rawPid}` : `PERSON ${rawPid}`) : String(rawPid);
                metaHtml += renderEvidenceMetaItem("PERSON", pidStr);
            }

            // VERDICT
            const rawVerdict = String(verdict || "REAL").toUpperCase();
            const displayVerdict = (rawVerdict === "FAKE") ? "DEEPFAKE" : rawVerdict;
            metaHtml += renderEvidenceMetaItem("VERDICT", displayVerdict, false, displayVerdict === "DEEPFAKE" ? "#EF4444" : (displayVerdict === "SUSPICIOUS" ? "#F59E0B" : "#10B981"));

            // CONFIDENCE & FAKE PROBABILITY
            const fakeProb = item.fake_probability !== undefined ? item.fake_probability : data.overall_fake_probability;
            if (fakeProb !== undefined && fakeProb !== null) {
                metaHtml += renderEvidenceMetaItem("FAKE PROBABILITY", formatPercent(normalizeProbability(fakeProb)));
            }
            if (data.overall_confidence !== undefined && data.overall_confidence !== null) {
                metaHtml += renderEvidenceMetaItem("CONFIDENCE", formatPercent(normalizeProbability(data.overall_confidence)));
            }

            // RISK
            const riskLevel = item.risk_level || data.risk_level;
            if (riskLevel) {
                const normRisk = String(riskLevel).toUpperCase();
                const riskColor = normRisk === "CRITICAL" || normRisk === "HIGH" ? "#EF4444" : (normRisk === "MEDIUM" ? "#F59E0B" : "#10B981");
                metaHtml += renderEvidenceMetaItem("RISK LEVEL", normRisk, false, riskColor);
            }
            const riskScore = item.risk_score ?? data.risk_score;
            if (typeof riskScore === "number") {
                metaHtml += renderEvidenceMetaItem("RISK SCORE", `${Math.round(riskScore * 100)}%`);
            }

            // FRAME INDEX
            const fNum = item.frame_number ?? item.frame_index ?? item.frame;
            if (fNum !== undefined && fNum !== null) {
                metaHtml += renderEvidenceMetaItem("FRAME INDEX", `#${fNum}`);
            }

            // SOURCE & ANALYSIS MODE
            if (data.filename) {
                metaHtml += renderEvidenceMetaItem("SOURCE VIDEO", data.filename, true);
            }
            if (data.analysis_mode) {
                metaHtml += renderEvidenceMetaItem("ANALYSIS MODE", String(data.analysis_mode).toUpperCase());
            }

            elements.evidenceMeta.innerHTML = metaHtml;
        }

        // 4. Detection Reasoning
        if (elements.evidenceReasoningBox && elements.evidenceReasoningText) {
            const reasoning = item.reasoning || data.verdict_reasoning;
            if (reasoning) {
                elements.evidenceReasoningText.textContent = reasoning;
                elements.evidenceReasoningBox.style.display = "block";
            } else {
                elements.evidenceReasoningBox.style.display = "none";
            }
        }

        // 5. Update Thumbnails Active State
        if (elements.evidenceThumbsStrip) {
            const thumbBtns = elements.evidenceThumbsStrip.querySelectorAll(".evidence-thumb-item");
            thumbBtns.forEach((btn, bIdx) => {
                if (bIdx === currentEvidenceIdx) {
                    btn.classList.add("active");
                } else {
                    btn.classList.remove("active");
                }
            });
        }
    }

    async function renderEvidence(data) {
        const elements = getElements();
        if (!elements.evidenceSection) return;
        currentEvidenceData = data;
        activeEvidenceList = [];

        // Collect available evidence items
        if (Array.isArray(data.evidence_frames) && data.evidence_frames.length > 0) {
            data.evidence_frames.forEach(f => {
                if (typeof f === "string") {
                    activeEvidenceList.push({ imageSrc: f, timestamp: data.timestamp, verdict: data.verdict });
                } else if (f && (f.thumbnail || f.url || f.frame_path || f.filepath)) {
                    activeEvidenceList.push({
                        imageSrc: f.thumbnail || f.url || f.frame_path,
                        frame_number: f.frame_number,
                        timestamp_seconds: f.timestamp_seconds,
                        timestamp: f.timestamp || data.timestamp,
                        fake_probability: f.fake_probability,
                        verdict: f.verdict || data.verdict,
                        risk_level: f.risk_level || data.risk_level,
                        risk_score: f.risk_score ?? data.risk_score
                    });
                }
            });
        }

        // If items lacked base64/url, try fetching from /api/evidence/<id>
        const hasVisibleImages = activeEvidenceList.some(item => Boolean(item.imageSrc));
        if (!hasVisibleImages) {
            let detId = data.id || data.detection_id;
            if (!detId) {
                try {
                    const hResp = await fetch("/api/history?limit=1");
                    if (hResp.ok) {
                        const hJson = await hResp.json();
                        const dets = hJson.detections || hJson;
                        if (Array.isArray(dets) && dets.length > 0) {
                            detId = dets[0].id;
                        }
                    }
                } catch (_) {}
            }
            if (detId) {
                try {
                    const evResp = await fetch(`/api/evidence/${detId}`);
                    if (evResp.ok) {
                        const evJson = await evResp.json();
                        if (Array.isArray(evJson.evidence_frames) && evJson.evidence_frames.length > 0) {
                            activeEvidenceList = evJson.evidence_frames.map(f => ({
                                imageSrc: f.thumbnail,
                                frame_number: f.frame_number,
                                timestamp_seconds: f.timestamp_seconds,
                                fake_probability: f.fake_probability,
                                verdict: data.verdict,
                                risk_level: data.risk_level,
                                risk_score: data.risk_score,
                                reasoning: data.verdict_reasoning
                            }));
                        }
                    }
                } catch (_) {}
            }
        }

        // If direct single evidence_frame exists
        if (activeEvidenceList.length === 0 && data.evidence_frame) {
            activeEvidenceList.push({
                imageSrc: data.evidence_frame,
                timestamp: data.timestamp,
                verdict: data.verdict,
                risk_level: data.risk_level,
                risk_score: data.risk_score
            });
        }

        // Render state
        if (activeEvidenceList.length > 0 && activeEvidenceList[0].imageSrc) {
            if (elements.evidenceEmpty) elements.evidenceEmpty.style.display = "none";
            if (elements.evidenceFrameContainer) elements.evidenceFrameContainer.style.display = "block";

            // Count badge
            if (elements.evidenceCountBadge) {
                elements.evidenceCountBadge.textContent = `${activeEvidenceList.length} FRAME${activeEvidenceList.length > 1 ? "S" : ""}`;
                elements.evidenceCountBadge.style.display = "inline-block";
            }

            // Thumbnail strip if > 1 items
            if (elements.evidenceThumbsStrip) {
                if (activeEvidenceList.length > 1) {
                    elements.evidenceThumbsStrip.innerHTML = activeEvidenceList.map((item, idx) => `
                        <div class="evidence-thumb-item${idx === 0 ? ' active' : ''}" onclick="selectEvidenceThumb(${idx})">
                            <img src="${item.imageSrc}" alt="Frame #${item.frame_number ?? (idx + 1)}" />
                            <span>${item.frame_number !== undefined ? `#${item.frame_number}` : `ITEM ${idx + 1}`}</span>
                        </div>
                    `).join("");
                    elements.evidenceThumbsStrip.style.display = "flex";
                } else {
                    elements.evidenceThumbsStrip.innerHTML = "";
                    elements.evidenceThumbsStrip.style.display = "none";
                }
            }

            displayEvidenceItem(0);
        } else {
            // Clean empty state — no artificial evidence
            if (elements.evidenceFrameContainer) elements.evidenceFrameContainer.style.display = "none";
            if (elements.evidenceCountBadge) elements.evidenceCountBadge.style.display = "none";
            if (elements.evidenceEmpty) elements.evidenceEmpty.style.display = "block";
        }
    }

    function openEvidenceModal() {
        const elements = getElements();
        if (!elements.evidenceModal || !activeEvidenceList || activeEvidenceList.length === 0) return;
        const item = activeEvidenceList[currentEvidenceIdx] || activeEvidenceList[0];
        const data = currentEvidenceData || {};

        if (elements.modalEvidenceImg) elements.modalEvidenceImg.src = item.imageSrc || item.thumbnail;
        if (elements.modalEvidenceTitle) elements.modalEvidenceTitle.textContent = "DETECTION EVIDENCE";

        if (elements.modalEvidenceMeta) {
            let modalMetaHtml = "";
            const ts = item.timestamp || (typeof item.timestamp_seconds === "number" ? `+${item.timestamp_seconds.toFixed(2)}s` : data.timestamp);
            if (ts) modalMetaHtml += `<div class="dash-modal-meta-item"><div class="dash-modal-meta-label">TIMESTAMP</div><div class="dash-modal-meta-value">${escapeHtml(ts)}</div></div>`;

            const verdict = String(item.verdict || data.verdict || "DEEPFAKE").toUpperCase();
            modalMetaHtml += `<div class="dash-modal-meta-item"><div class="dash-modal-meta-label">VERDICT</div><div class="dash-modal-meta-value" style="color:${verdict === 'DEEPFAKE' || verdict === 'FAKE' ? '#EF4444' : (verdict === 'SUSPICIOUS' ? '#F59E0B' : '#10B981')}">${escapeHtml(verdict)}</div></div>`;

            const fakeProb = item.fake_probability !== undefined ? item.fake_probability : data.overall_fake_probability;
            if (fakeProb !== undefined && fakeProb !== null) {
                modalMetaHtml += `<div class="dash-modal-meta-item"><div class="dash-modal-meta-label">FAKE PROBABILITY</div><div class="dash-modal-meta-value">${formatPercent(normalizeProbability(fakeProb))}</div></div>`;
            }

            const riskLevel = item.risk_level || data.risk_level;
            if (riskLevel) {
                modalMetaHtml += `<div class="dash-modal-meta-item"><div class="dash-modal-meta-label">RISK LEVEL</div><div class="dash-modal-meta-value" style="color:#EF4444;">${escapeHtml(String(riskLevel).toUpperCase())}</div></div>`;
            }

            const fNum = item.frame_number ?? item.frame_index ?? item.frame;
            if (fNum !== undefined && fNum !== null) {
                modalMetaHtml += `<div class="dash-modal-meta-item"><div class="dash-modal-meta-label">FRAME INDEX</div><div class="dash-modal-meta-value">#${escapeHtml(String(fNum))}</div></div>`;
            }

            if (data.filename) {
                modalMetaHtml += `<div class="dash-modal-meta-item"><div class="dash-modal-meta-label">SOURCE VIDEO</div><div class="dash-modal-meta-value">${escapeHtml(data.filename)}</div></div>`;
            }

            elements.modalEvidenceMeta.innerHTML = modalMetaHtml;
        }

        if (elements.modalEvidenceReasoning && elements.modalEvidenceReasoningText) {
            const reasoning = item.reasoning || data.verdict_reasoning;
            if (reasoning) {
                elements.modalEvidenceReasoningText.textContent = reasoning;
                elements.modalEvidenceReasoning.style.display = "block";
            } else {
                elements.modalEvidenceReasoning.style.display = "none";
            }
        }

        elements.evidenceModal.style.display = "flex";
    }

    function closeEvidenceModal() {
        const elements = getElements();
        if (elements.evidenceModal) elements.evidenceModal.style.display = "none";
    }

    window.openEvidenceModal = openEvidenceModal;
    window.closeEvidenceModal = closeEvidenceModal;
    window.selectEvidenceThumb = function(idx) { displayEvidenceItem(idx); };

    // ------------------------------------------------------------
    // RENDER FRAME RESULTS TABLE
    // ------------------------------------------------------------
    function renderFrameResults(results, perPersonResults) {
        const elements = getElements();
        if (!elements.frameResultsCard || !elements.frameResults) return;

        let rows = Array.isArray(results) && results.length > 0 ? results : [];
        if (rows.length === 0 && Array.isArray(perPersonResults)) {
            rows = [];
            perPersonResults.forEach((person, pIdx) => {
                const preds = Array.isArray(person.efficientnet_predictions) ? person.efficientnet_predictions : [];
                preds.forEach(pred => {
                    rows.push({
                        ...pred,
                        face_index: person.person_id ?? (pIdx + 1)
                    });
                });
            });
            rows.sort((a, b) => Number(a.frame_number ?? 0) - Number(b.frame_number ?? 0));
        }

        if (rows.length === 0) {
            elements.frameResults.innerHTML = "";
            elements.frameResultsCard.style.display = "none";
            return;
        }

        elements.frameResults.innerHTML = rows.map(result => {
            const frameNum = Number(result.frame_number ?? result.frame ?? 0);
            const faceIdx = Number(result.face_index ?? 0);
            const fakeProb = normalizeProbability(result.fake_probability);
            const conf = normalizeProbability(result.confidence);

            let label = result.verdict ? String(result.verdict).toUpperCase() : (fakeProb >= 0.40 ? "DEEPFAKE" : (fakeProb >= 0.10 ? "SUSPICIOUS" : "REAL"));
            if (label === "FAKE") label = "DEEPFAKE";

            const pillClass = label === "DEEPFAKE" || label === "FAKE" ? "fake" : (label === "SUSPICIOUS" ? "suspicious" : "real");

            return `
                <tr>
                    <td style="color:#888888;">#${frameNum}</td>
                    <td>Face #${faceIdx}</td>
                    <td><span class="status-pill ${pillClass}">${label}</span></td>
                    <td style="color:var(--dg-ink); font-weight:600;">${formatPercent(fakeProb)}</td>
                    <td style="color:#888888;">${formatPercent(conf)}</td>
                </tr>
            `;
        }).join("");

        elements.frameResultsCard.style.display = "block";
    }

    // ------------------------------------------------------------
    // PUBLIC API & EXPOSURE
    // ------------------------------------------------------------
    window.DeepGuardUpload = {
        init: initUpload,
        stageFile: stageFile,
        uploadAndAnalyze: uploadAndAnalyze,
        displayResults: displayResults,
        resetUpload: resetAll,
        validateFile: validateFile
    };

    // Global backward-compatibility hooks
    window.handleFile = stageFile;
    window.uploadAndAnalyze = uploadAndAnalyze;
    window.displayResults = displayResults;
    window.resetUpload = resetAll;

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", initUpload, { once: true });
    } else {
        initUpload();
    }
})();
