/**
 * ================================================================
 * DeepGuard - Dashboard
 * ================================================================
 *
 * Handles:
 *  - Dashboard statistics
 *  - Detection history
 *  - Call history
 *  - Charts
 *  - Refresh
 *  - Clear history
 *  - CSV export
 *  - Tabs
 *
 * ================================================================
 */


/* ================================================================
   GLOBAL VARIABLES
================================================================ */

let distributionChart = null;
let timelineChart = null;

let dashboardHistory = [];
let dashboardCalls = [];

let dashboardLoading = false;


/* ================================================================
   INITIALIZATION
================================================================ */

document.addEventListener("DOMContentLoaded", function () {

    console.log("DeepGuard Dashboard initialized");

    const searchInput = document.getElementById("dashSearchInput");
    const sourceFilter = document.getElementById("dashSourceFilter");
    const verdictFilter = document.getElementById("dashVerdictFilter");

    if (searchInput) searchInput.addEventListener("input", applyDashboardFilters);
    if (sourceFilter) sourceFilter.addEventListener("change", applyDashboardFilters);
    if (verdictFilter) verdictFilter.addEventListener("change", applyDashboardFilters);

    document.addEventListener("keydown", function (e) {
        if (e.key === "Escape") closeEvidenceModal();
    });

    initializeDashboard();

});


async function initializeDashboard() {

    try {

        await refreshDashboard();

    } catch (error) {

        console.error(
            "Dashboard initialization error:",
            error
        );

    }

}


/* ================================================================
   API HELPER
================================================================ */

async function fetchJSON(url, options = {}) {

    const response = await fetch(url, {

        credentials: "same-origin",

        headers: {
            "Accept": "application/json",

            ...(options.body
                ? {
                    "Content-Type":
                        "application/json"
                }
                : {})
        },

        ...options

    });


    if (!response.ok) {

        let message =
            `HTTP ${response.status}`;

        try {

            const errorData =
                await response.json();

            if (errorData.message) {
                message = errorData.message;
            }

            if (errorData.error) {
                message = errorData.error;
            }

        } catch (_) {
            // Response was not JSON.
        }

        throw new Error(message);
    }


    const contentType =
        response.headers.get("content-type") || "";


    if (contentType.includes("application/json")) {

        return await response.json();

    }


    return await response.text();

}


/* ================================================================
   REFRESH DASHBOARD
================================================================ */

async function refreshDashboard(forceRefresh = false) {

    if (dashboardLoading) {
        return;
    }


    dashboardLoading = true;


    const refreshBtn =
        document.getElementById("refreshBtn");


    if (refreshBtn) {

        refreshBtn.disabled = true;

        refreshBtn.innerHTML =
            "⏳ Refreshing...";

    }


    try {

        console.log(
            "Refreshing dashboard..."
        );


        const historyUrl = forceRefresh ? "/api/history?refresh=1" : "/api/history";

        /*
         * Fetch detection history and call history concurrently.
         */

        const [historyData] = await Promise.all([
            fetchJSON(historyUrl),
            loadCallHistory(forceRefresh)
        ]);


        console.log(
            "History response:",
            historyData
        );


        /*
         * Normalize API response.
         */

        dashboardHistory =
            normalizeHistoryResponse(
                historyData
            );


        /*
         * Render everything using authoritative SQL stats when provided.
         */

        updateStatistics(
            dashboardHistory,
            historyData && historyData.stats ? historyData.stats : null
        );


        applyDashboardFilters();

        renderIncidentsTable(
            dashboardHistory
        );


        updateCharts(
            dashboardHistory,
            historyData && historyData.stats ? historyData.stats : null
        );


        console.log(
            "Dashboard refreshed successfully"
        );


    } catch (error) {

        console.error(
            "Dashboard refresh error:",
            error
        );


        showDashboardMessage(
            "Unable to load dashboard data. Please check that the Flask server is running.",
            "error"
        );


    } finally {

        dashboardLoading = false;


        if (refreshBtn) {

            refreshBtn.disabled = false;

            refreshBtn.innerHTML =
                "🔄 Refresh";

        }

    }

}


/* ================================================================
   NORMALIZE HISTORY RESPONSE
================================================================ */

function normalizeHistoryResponse(data) {

    /*
     * Possible backend formats:
     *
     * [
     *   {...},
     *   {...}
     * ]
     *
     * OR
     *
     * {
     *   history: [...]
     * }
     *
     * OR
     *
     * {
     *   detections: [...]
     * }
     */

    if (Array.isArray(data)) {

        return data;

    }


    if (
        data &&
        Array.isArray(data.history)
    ) {

        return data.history;

    }


    if (
        data &&
        Array.isArray(data.detections)
    ) {

        return data.detections;

    }


    if (
        data &&
        Array.isArray(data.results)
    ) {

        return data.results;

    }


    return [];

}


/* ================================================================
   NORMALIZE INDIVIDUAL RECORD
================================================================ */

function normalizeRecord(record) {

    if (!record) {
        return {};
    }


    const fakeProbability =
        getFakeProbability(record);


    const label =
        getDetectionLabel(
            record,
            fakeProbability
        );


    const confidence =
        getConfidence(
            record,
            fakeProbability
        );


    return {

        id:
            record.id ??
            record.detection_id ??
            null,

        timestamp:
            record.timestamp ??
            record.created_at ??
            record.createdAt ??
            record.time ??
            "",

        type:
            record.type ??
            record.source ??
            record.detection_type ??
            "webcam",

        label: label,

        fake_probability:
            fakeProbability,

        confidence:
            confidence,

        faces:
            Number(
                record.faces ??
                record.faces_detected ??
                record.face_count ??
                0
            ),

        file:
            record.file ??
            record.filename ??
            record.file_name ??
            record.video_filename ??
            null,

        verdict:
            record.verdict ??
            label,

        risk_level:
            record.risk_level ??
            (label === "FAKE" ? "HIGH" : "LOW"),

        risk_score:
            typeof record.risk_score === "number"
                ? record.risk_score
                : (label === "FAKE" ? fakeProbability : 0.0),

        temporal_consistency:
            typeof record.temporal_consistency === "number"
                ? record.temporal_consistency
                : null,

        verdict_reasoning:
            record.verdict_reasoning ??
            ""

    };

}


/* ================================================================
   FAKE PROBABILITY
================================================================ */

function getFakeProbability(record) {

    let value =
        record.fake_probability ??
        record.fakeProbability ??
        record.fake_prob ??
        record.fakeProb;


    /*
     * Some APIs may return probability
     * as a percentage instead of 0-1.
     */

    if (value === undefined || value === null) {

        if (
            record.real_probability !== undefined
        ) {

            value =
                1 -
                Number(
                    record.real_probability
                );

        }

    }


    value = Number(value);


    if (!Number.isFinite(value)) {
        return 0;
    }


    /*
     * If value is 0-100,
     * convert to 0-1.
     */

    if (value > 1) {

        value =
            value / 100;

    }


    return Math.max(
        0,
        Math.min(1, value)
    );

}


/* ================================================================
   LABEL
================================================================ */

function getDetectionLabel(
    record,
    fakeProbability
) {

    if (record.verdict) {
        const v = String(record.verdict).toUpperCase();
        if (v === "DEEPFAKE" || v === "FAKE") return "DEEPFAKE";
        if (v === "SUSPICIOUS") return "SUSPICIOUS";
        if (v === "REAL") return "REAL";
    }

    const rawLabel =
        record.label ??
        record.result ??
        record.prediction ??
        record.classification ??
        record.status;


    if (typeof rawLabel === "string") {

        const label =
            rawLabel.toUpperCase();

        if (label.includes("DEEPFAKE") || label.includes("FAKE")) {
            return "DEEPFAKE";
        }

        if (label.includes("SUSPICIOUS")) {
            return "SUSPICIOUS";
        }

        if (label.includes("REAL")) {
            return "REAL";
        }

    }


    /*
     * Application verdict policy:
     * fake_probability >= 0.40 -> DEEPFAKE
     * fake_probability >= 0.10 -> SUSPICIOUS
     * otherwise -> REAL
     */

    return fakeProbability >= 0.40
        ? "DEEPFAKE"
        : fakeProbability >= 0.10
            ? "SUSPICIOUS"
            : "REAL";

}


/* ================================================================
   CONFIDENCE
================================================================ */

function getConfidence(
    record,
    fakeProbability
) {

    let confidence =
        record.confidence;


    confidence =
        Number(confidence);


    if (
        !Number.isFinite(confidence)
    ) {

        /*
         * Confidence can be approximated
         * from the predicted class.
         */

        confidence =
            Math.max(
                fakeProbability,
                1 - fakeProbability
            );

    }


    if (confidence > 1) {

        confidence =
            confidence / 100;

    }


    return Math.max(
        0,
        Math.min(1, confidence)
    );

}


/* ================================================================
   UPDATE STATISTICS
================================================================ */

function updateStatistics(records, serverStats = null) {

    const normalized =
        records.map(
            normalizeRecord
        );


    let total =
        normalized.length;


    let threats =
        normalized.filter(
            r => (r.verdict ? (r.verdict.toUpperCase().includes("FAKE") || r.verdict.toUpperCase() === "DEEPFAKE") : (r.label === "FAKE" || r.label === "DEEPFAKE"))
        ).length;


    let real =
        normalized.filter(
            r => (r.verdict ? r.verdict.toUpperCase() === "REAL" : r.label === "REAL")
        ).length;


    let suspicious =
        normalized.filter(
            r => (r.verdict ? r.verdict.toUpperCase().includes("SUSPICIOUS") : (r.label && r.label.toUpperCase().includes("SUSPICIOUS")))
        ).length;


    let averageConfidence = 0;


    if (total > 0) {

        const sum =
            normalized.reduce(
                (acc, record) =>
                    acc + record.confidence,
                0
            );


        averageConfidence =
            sum / total;

    }

    if (serverStats && typeof serverStats.total === "number") {
        total = serverStats.total;
        real = Number(serverStats.reals ?? real);
        suspicious = Number(serverStats.suspicious ?? suspicious);
        threats = Number(serverStats.fakes ?? threats);
        if (typeof serverStats.avg_confidence === "number" && total > 0) {
            averageConfidence = serverStats.avg_confidence;
        }
    }


    setCounter(
        "totalScans",
        total
    );


    setCounter(
        "threatsDetected",
        threats
    );


    setCounter(
        "suspiciousDetected",
        suspicious
    );


    setCounter(
        "realDetected",
        real
    );


    const avgElement =
        document.getElementById(
            "avgConfidence"
        );


    if (avgElement) {

        avgElement.textContent =
            `${(
                averageConfidence * 100
            ).toFixed(1)}%`;

    }

}


/* ================================================================
   COUNTERS
================================================================ */

function setCounter(
    elementId,
    value
) {

    const element =
        document.getElementById(
            elementId
        );


    if (!element) {
        return;
    }


    element.dataset.target =
        String(value);


    element.textContent =
        String(value);

}


/* ================================================================
   HISTORY TABLE
================================================================ */

function renderHistoryTable(records) {

    const table =
        document.getElementById(
            "historyTable"
        );


    if (!table) {
        return;
    }


    if (
        !records ||
        records.length === 0
    ) {

        table.innerHTML = `

            <tr>

                <td colspan="8">

                    <div class="dash-empty-state">

                        <span class="empty-icon">
                            📊
                        </span>

                        <h3>
                            No Detection History
                        </h3>

                        <p>
                            Start scanning with webcam or upload a video to populate telemetry.
                        </p>

                    </div>

                </td>

            </tr>

        `;

        return;

    }


    const normalized =
        records.map(
            normalizeRecord
        );


    table.innerHTML =
        normalized
            .map(
                record =>
                    createHistoryRow(
                        record
                    )
            )
            .join("");

}


/* ================================================================
   CREATE HISTORY ROW
================================================================ */

function createHistoryRow(record) {

    const timestamp =
        formatTimestamp(
            record.timestamp
        );

    const type =
        escapeHTML(
            String(
                record.type || "webcam"
            )
        );

    const fakePercent =
        (
            record.fake_probability *
            100
        ).toFixed(1);

    const faces =
        Number.isFinite(
            record.faces
        )
            ? record.faces
            : 0;

    const file =
        record.file
            ? escapeHTML(
                String(record.file)
            )
            : (record.verdict_reasoning ? escapeHTML(String(record.verdict_reasoning)) : "—");

    const verdict = String(record.verdict || record.label || "REAL").toUpperCase();
    const riskLevel = String(record.risk_level || (verdict === "DEEPFAKE" || verdict === "FAKE" ? "HIGH" : "LOW")).toUpperCase();

    // 3-Tier Verdict Pill
    let verdictHTML = "";
    if (verdict === "DEEPFAKE" || verdict === "FAKE") {
        verdictHTML = `<span class="status-pill pill-fake">■ DEEPFAKE</span>`;
    } else if (verdict === "SUSPICIOUS") {
        verdictHTML = `<span class="status-pill pill-suspicious">▲ SUSPICIOUS</span>`;
    } else {
        verdictHTML = `<span class="status-pill pill-real">● REAL</span>`;
    }

    // Risk Level Pill
    let riskHTML = "";
    if (riskLevel === "CRITICAL" || riskLevel === "HIGH") {
        riskHTML = `<span class="status-pill pill-danger" style="font-family:'JetBrains Mono',monospace;">${riskLevel}</span>`;
    } else if (riskLevel === "MEDIUM") {
        riskHTML = `<span class="status-pill pill-suspicious" style="font-family:'JetBrains Mono',monospace;">MEDIUM</span>`;
    } else {
        riskHTML = `<span class="status-pill pill-real" style="font-family:'JetBrains Mono',monospace;">LOW</span>`;
    }

    const temporalText = record.temporal_consistency !== null
        ? `${(record.temporal_consistency * 100).toFixed(0)}%`
        : "—";

    return `
        <tr>
            <td style="font-family:'JetBrains Mono',monospace; font-size:12px; color:var(--tbx-text-muted);">${escapeHTML(timestamp)}</td>
            <td><span class="status-pill pill-source">${type}</span></td>
            <td>${verdictHTML}</td>
            <td>${riskHTML}</td>
            <td style="font-family:'JetBrains Mono',monospace; font-weight:600; color:var(--tbx-text-strong);">${fakePercent}%</td>
            <td style="font-family:'JetBrains Mono',monospace; color:var(--tbx-text-muted);">${temporalText}</td>
            <td style="font-family:'JetBrains Mono',monospace;">${faces}</td>
            <td style="max-width:180px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:var(--tbx-text-muted);" title="${file}">${file}</td>
        </tr>
    `;
}


/* ================================================================
   INCIDENTS TABLE (STEP 10 & 11)
================================================================ */

function renderIncidentsTable(records) {
    const table = document.getElementById("incidentsTable");
    if (!table) return;

    if (!records || records.length === 0) {
        table.innerHTML = `
            <tr>
                <td colspan="7">
                    <div class="dash-empty-state">
                        <span class="empty-icon">🛡️</span>
                        <h3>Zero Critical Incidents Recorded</h3>
                        <p>DeepGuard has not detected high-risk deepfakes or active threats.</p>
                    </div>
                </td>
            </tr>
        `;
        return;
    }

    const normalized = records.map(normalizeRecord);
    const incidents = normalized.filter(r =>
        r.risk_level === "HIGH" ||
        r.risk_level === "CRITICAL" ||
        r.verdict === "DEEPFAKE" ||
        r.label === "FAKE" ||
        r.fake_probability >= 0.50
    );

    if (incidents.length === 0) {
        table.innerHTML = `
            <tr>
                <td colspan="7">
                    <div class="dash-empty-state">
                        <span class="empty-icon">🛡️</span>
                        <h3>All Systems Clear</h3>
                        <p>No high-risk deepfake incidents found in detection history.</p>
                    </div>
                </td>
            </tr>
        `;
        return;
    }

    table.innerHTML = incidents.map(inc => {
        const timestamp = formatTimestamp(inc.timestamp);
        const type = escapeHTML(String(inc.type || "webcam"));
        const fakePercent = (inc.fake_probability * 100).toFixed(1);
        const scorePercent = (inc.risk_score * 100).toFixed(0);
        const reasoning = inc.verdict_reasoning ? escapeHTML(String(inc.verdict_reasoning)) : "High-confidence model anomaly detected";

        return `
            <tr>
                <td style="font-family:'JetBrains Mono',monospace; font-size:12px; color:var(--tbx-text-muted);">${escapeHTML(timestamp)}</td>
                <td><span class="status-pill pill-source">${type}</span></td>
                <td>
                    <span class="status-pill pill-fake">
                        ■ DEEPFAKE (${fakePercent}%)
                    </span>
                </td>
                <td>
                    <span class="status-pill pill-danger" style="font-family:'JetBrains Mono',monospace;">
                        ${inc.risk_level} (${scorePercent}%)
                    </span>
                </td>
                <td style="max-width:220px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:var(--tbx-text-muted);" title="${reasoning}">
                    ${reasoning}
                </td>
                <td style="font-family:'JetBrains Mono',monospace;">${inc.faces}</td>
                <td>
                    <button type="button" class="dash-btn" style="padding:4px 10px; font-size:11px;" onclick="openIncidentDetails('${inc.id}', '${inc.fake_probability}', '${inc.risk_level}', '${escapeHTML(inc.type)}')">
                        <span>🔍</span> Inspect
                    </button>
                </td>
            </tr>
        `;
    }).join("");
}

function openIncidentDetails(id, fakeProb, riskLevel, type) {
    const modal = document.getElementById("evidenceModal");
    const meta = document.getElementById("modalEvidenceMeta");
    const title = document.getElementById("modalEvidenceTitle");
    const img = document.getElementById("modalEvidenceImg");
    if (!modal) return;

    if (title) title.textContent = "DETECTION EVIDENCE";
    if (img) {
        img.src = `/api/detections/${id}/evidence`;
        img.onerror = function() {
            this.src = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='400' height='200' viewBox='0 0 400 200'%3E%3Crect width='400' height='200' fill='%230F0F10'/%3E%3Ctext x='50%25' y='50%25' dominant-baseline='middle' text-anchor='middle' fill='%23666666' font-family='monospace' font-size='13'%3EEvidence Frame In Vault%3C/text%3E%3C/svg%3E";
        };
    }

    if (meta) {
        meta.innerHTML = `
            <div class="dash-modal-meta-item">
                <div class="dash-modal-meta-label">INCIDENT REF</div>
                <div class="dash-modal-meta-value">#${id || 'N/A'}</div>
            </div>
            <div class="dash-modal-meta-item">
                <div class="dash-modal-meta-label">VERDICT</div>
                <div class="dash-modal-meta-value" style="color:#EF4444;">DEEPFAKE</div>
            </div>
            <div class="dash-modal-meta-item">
                <div class="dash-modal-meta-label">FAKE PROBABILITY</div>
                <div class="dash-modal-meta-value">${(Number(fakeProb) * 100).toFixed(1)}%</div>
            </div>
            <div class="dash-modal-meta-item">
                <div class="dash-modal-meta-label">RISK LEVEL</div>
                <div class="dash-modal-meta-value" style="color:#EF4444;">${riskLevel}</div>
            </div>
            <div class="dash-modal-meta-item">
                <div class="dash-modal-meta-label">SOURCE CHANNEL</div>
                <div class="dash-modal-meta-value">${type.toUpperCase()}</div>
            </div>
        `;
    }

    modal.style.display = "flex";
}

function closeEvidenceModal() {
    const modal = document.getElementById("evidenceModal");
    if (modal) modal.style.display = "none";
}

window.openIncidentDetails = openIncidentDetails;
window.closeEvidenceModal = closeEvidenceModal;


function applyDashboardFilters() {
    const query = (document.getElementById("dashSearchInput")?.value || "").trim().toLowerCase();
    const source = (document.getElementById("dashSourceFilter")?.value || "ALL").toLowerCase();
    const verdict = (document.getElementById("dashVerdictFilter")?.value || "ALL").toUpperCase();

    const filtered = dashboardHistory.filter(raw => {
        const rec = normalizeRecord(raw);
        if (source !== "all" && String(rec.type || "webcam").toLowerCase() !== source) {
            return false;
        }
        const label = String(rec.verdict || rec.label || "").toUpperCase();
        if (verdict !== "ALL") {
            if (verdict === "DEEPFAKE") {
                if (!label.includes("FAKE")) return false;
            } else if (label !== verdict) {
                return false;
            }
        }
        if (query) {
            const haystack = `${rec.filename || ""} ${rec.verdict_reasoning || ""} ${rec.type || ""} ${label} ${rec.risk_level || ""}`.toLowerCase();
            if (!haystack.includes(query)) return false;
        }
        return true;
    });

    renderHistoryTable(filtered);
}

function exportDashboardJSON() {
    const payload = {
        exported_at: new Date().toISOString(),
        total_records: dashboardHistory.length,
        detections: dashboardHistory,
        calls: dashboardCalls,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "deepguard_dashboard_telemetry.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
}

window.applyDashboardFilters = applyDashboardFilters;
window.exportDashboardJSON = exportDashboardJSON;

/* ================================================================
   CHARTS
================================================================ */

let lastChartArgs = null;

function getChartThemePalette() {
    return {
        isDark: true,
        surface: "#12121F",
        emptySlice: "#1E1E32",
        accent: "#6366F1",
        accent2: "#7C3AED",
        accentFill: "rgba(99, 102, 241, 0.24)",
        tick: "#94A3B8",
        grid: "rgba(255, 255, 255, 0.06)",
        tooltipBg: "#0F0F1A",
        tooltipBorder: "rgba(255, 255, 255, 0.14)",
    };
}

window.addEventListener("deepguard:themechange", () => {
    if (lastChartArgs) {
        updateDistributionChart(lastChartArgs.normalized, lastChartArgs.serverStats);
        updateTimelineChart(lastChartArgs.normalized);
    }
});

function updateCharts(records, serverStats = null) {

    const normalized =
        records
            .map(normalizeRecord)
            .reverse();

    lastChartArgs = { normalized, serverStats };

    updateDistributionChart(
        normalized,
        serverStats
    );


    updateTimelineChart(
        normalized
    );

}


/* ================================================================
   DISTRIBUTION CHART
================================================================ */

function updateDistributionChart(
    records,
    serverStats = null
) {

    const canvas =
        document.getElementById(
            "distributionChart"
        );


    if (!canvas) {
        return;
    }


    let realCount =
        records.filter(
            r => (r.verdict ? r.verdict.toUpperCase() === "REAL" : r.label === "REAL")
        ).length;


    let suspiciousCount =
        records.filter(
            r => (r.verdict ? r.verdict.toUpperCase().includes("SUSPICIOUS") : (r.label && r.label.toUpperCase().includes("SUSPICIOUS")))
        ).length;


    let fakeCount =
        records.filter(
            r => (r.verdict ? (r.verdict.toUpperCase().includes("FAKE") || r.verdict.toUpperCase() === "DEEPFAKE") : (r.label === "FAKE" || r.label === "DEEPFAKE"))
        ).length;

    if (serverStats && typeof serverStats.total === "number") {
        realCount = Number(serverStats.reals ?? realCount);
        suspiciousCount = Number(serverStats.suspicious ?? suspiciousCount);
        fakeCount = Number(serverStats.fakes ?? fakeCount);
    }


    if (distributionChart) {

        distributionChart.destroy();

        distributionChart = null;

    }


    const hasData = (realCount + suspiciousCount + fakeCount) > 0;

    const chartLabels = hasData
        ? ["Verified Real", "Suspicious", "Deepfake"]
        : ["No Data"];

    const chartData = hasData
        ? [realCount, suspiciousCount, fakeCount]
        : [1];

    const palette = getChartThemePalette();
    const chartColors = hasData
        ? ["#10B981", "#F59E0B", "#EF4444"]
        : [palette.emptySlice];


    distributionChart =
        new Chart(
            canvas.getContext("2d"),
            {

                type: "doughnut",

                data: {

                    labels: chartLabels,

                    datasets: [
                        {

                            data: chartData,

                            backgroundColor: chartColors,

                            borderColor: palette.surface,

                            borderWidth: 2

                        }
                    ]

                },

                options: {

                    responsive: true,

                    maintainAspectRatio: false,

                    cutout: "68%",

                    plugins: {

                        legend: {

                            position: "right",

                            labels: {

                                color: palette.tick,

                                usePointStyle: true,

                                pointStyle: "circle",

                                boxWidth: 8,

                                padding: 14,

                                font: {
                                    family: "'Inter', sans-serif",
                                    size: 11.5
                                }

                            }

                        },

                        tooltip: {
                            backgroundColor: "#0F0F1A",
                            titleColor: "#FFFFFF",
                            bodyColor: "#E2E8F0",
                            borderColor: "rgba(255, 255, 255, 0.14)",
                            borderWidth: 1,
                            padding: 10,
                            cornerRadius: 10
                        }

                    }

                }

            }
        );

}


/* ================================================================
   TIMELINE CHART
================================================================ */

function updateTimelineChart(
    records
) {

    const canvas =
        document.getElementById(
            "timelineChart"
        );


    if (!canvas) {
        return;
    }


    if (timelineChart) {

        timelineChart.destroy();

        timelineChart = null;

    }


    const limited =
        records.slice(-30);


    const labels =
        limited.length > 0
            ? limited.map(record => formatShortTime(record.timestamp))
            : ["Initial"];


    const values =
        limited.length > 0
            ? limited.map(record => Number((record.confidence * 100).toFixed(1)))
            : [0];


    timelineChart =
        new Chart(
            canvas.getContext("2d"),
            {

                type: "line",

                data: {

                    labels: labels,

                    datasets: [

                        {

                            label:
                                "Inference Confidence %",

                            data:
                                values,

                            borderColor:
                                getChartThemePalette().accent,

                            backgroundColor: (context) => {
                                const chart = context.chart;
                                const { ctx, chartArea } = chart;
                                if (!chartArea) return getChartThemePalette().accentFill;
                                const grad = ctx.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
                                grad.addColorStop(0, "rgba(99, 102, 241, 0.34)");
                                grad.addColorStop(0.55, "rgba(124, 58, 237, 0.12)");
                                grad.addColorStop(1, "rgba(124, 58, 237, 0.0)");
                                return grad;
                            },

                            borderWidth:
                                2.2,

                            pointRadius:
                                3,

                            pointHoverRadius:
                                5,

                            pointBorderColor:
                                "#12121F",

                            pointBorderWidth:
                                1.5,

                            pointBackgroundColor:
                                "#818CF8",

                            tension:
                                0.3,

                            fill:
                                true

                        }

                    ]

                },

                options: {

                    responsive: true,

                    maintainAspectRatio: false,

                    scales: {

                        x: {

                            ticks: {

                                color:
                                    getChartThemePalette().tick,

                                maxRotation:
                                    45,

                                font: {
                                    family: "'JetBrains Mono', monospace",
                                    size: 10
                                }

                            },

                            grid: {

                                color:
                                    getChartThemePalette().grid

                            }

                        },

                        y: {

                            min: 0,

                            max: 100,

                            ticks: {

                                color:
                                    getChartThemePalette().tick,

                                font: {
                                    family: "'JetBrains Mono', monospace",
                                    size: 10
                                },

                                callback:
                                    value =>
                                        `${value}%`

                            },

                            grid: {

                                color:
                                    getChartThemePalette().grid

                            }

                        }

                    },

                    plugins: {

                        legend: {

                            labels: {

                                color:
                                    getChartThemePalette().tick,

                                boxWidth: 10,

                                font: {
                                    family: "'Inter', sans-serif",
                                    size: 11.5
                                }

                            }

                        },

                        tooltip: {
                            backgroundColor: "#0F0F1A",
                            titleColor: "#FFFFFF",
                            bodyColor: "#E2E8F0",
                            borderColor: "rgba(255, 255, 255, 0.14)",
                            borderWidth: 1,
                            padding: 10,
                            cornerRadius: 10
                        }

                    }

                }

            }
        );

}


/* ================================================================
   CLEAR HISTORY
================================================================ */

async function clearHistory() {

    const clearBtn =
        document.getElementById(
            "clearBtn"
        );


    /*
     * Prevent accidental deletion.
     */

    const confirmed =
        window.confirm(
            "Are you sure you want to clear ALL detection history?\n\nThis action cannot be undone."
        );


    if (!confirmed) {
        return;
    }


    if (clearBtn) {

        clearBtn.disabled = true;

        clearBtn.innerHTML =
            "⏳ Clearing...";

    }


    try {

        console.log(
            "Clearing detection history..."
        );


        /*
         * IMPORTANT:
         *
         * This matches the backend clear
         * endpoint.
         */

        const result =
            await fetchJSON(
                "/api/history/clear",
                {
                    method: "POST"
                }
            );


        console.log(
            "Clear response:",
            result
        );


        /*
         * Clear local data immediately.
         */

        dashboardHistory = [];


        /*
         * Reset statistics.
         */

        updateStatistics([]);


        /*
         * Reset history table.
         */

        renderHistoryTable([]);


        /*
         * Reset charts.
         */

        updateCharts([]);


        /*
         * Show success message.
         */

        showDashboardMessage(
            "Detection history cleared successfully.",
            "success"
        );


        /*
         * Refresh from server to confirm
         * database is actually empty.
         */

        await refreshDashboard();


    } catch (error) {

        console.error(
            "Clear history error:",
            error
        );


        showDashboardMessage(
            "Could not clear detection history: " +
            error.message,
            "error"
        );


    } finally {

        if (clearBtn) {

            clearBtn.disabled = false;

            clearBtn.innerHTML =
                "🗑 Clear";

        }

    }

}


/* ================================================================
   CALL HISTORY
================================================================ */

async function loadCallHistory(forceRefresh = false) {

    try {

        const data =
            await fetchJSON(
                forceRefresh ? "/api/calls?refresh=1" : "/api/calls"
            );


        dashboardCalls =
            normalizeCallResponse(
                data
            );


        renderCallHistory(
            dashboardCalls
        );


    } catch (error) {

        /*
         * Call history is optional.
         *
         * Do not break the dashboard
         * if this endpoint isn't available.
         */

        console.warn(
            "Call history unavailable:",
            error.message
        );


        dashboardCalls = [];

        renderCallHistory([]);

    }

}


/* ================================================================
   NORMALIZE CALL RESPONSE
================================================================ */

function normalizeCallResponse(data) {

    if (Array.isArray(data)) {
        return data;
    }


    if (
        data &&
        Array.isArray(data.calls)
    ) {
        return data.calls;
    }


    if (
        data &&
        Array.isArray(data.history)
    ) {
        return data.history;
    }


    return [];

}


/* ================================================================
   CALL HISTORY TABLE
================================================================ */

function renderCallHistory(
    calls
) {

    const table =
        document.getElementById(
            "callHistoryTable"
        );


    if (!table) {
        return;
    }


    if (
        !calls ||
        calls.length === 0
    ) {

        table.innerHTML = `

            <tr>

                <td colspan="5">

                    <div class="dash-empty-state">

                        <span class="empty-icon">
                            📞
                        </span>

                        <h3>
                            No Call History
                        </h3>

                        <p>
                            Participate in or host a secure video call to inspect session records.
                        </p>

                    </div>

                </td>

            </tr>

        `;

        return;

    }


    table.innerHTML =
        calls
            .map(
                call => {

                    const room =
                        call.room_code ??
                        call.room ??
                        call.roomCode ??
                        "—";


                    const started =
                        call.started_at ??
                        call.started ??
                        call.created_at ??
                        "—";


                    const ended =
                        call.ended_at ??
                        call.ended ??
                        "—";


                    const participants =
                        call.participants ??
                        call.participant_count ??
                        0;


                    const alerts =
                        call.deepfake_alerts ??
                        call.alerts ??
                        call.alert_count ??
                        0;


                    const alertsPill = alerts > 0
                        ? `<span class="status-pill pill-fake">${alerts} ALERTS</span>`
                        : `<span class="status-pill pill-real">0 ALERTS</span>`;

                    return `

                        <tr>

                            <td style="font-family:'JetBrains Mono',monospace; font-weight:600; color:var(--tbx-text-strong);">
                                ${escapeHTML(
                        String(room)
                    )}
                            </td>

                            <td style="font-family:'JetBrains Mono',monospace; font-size:12px; color:var(--tbx-text-muted);">
                                ${escapeHTML(
                        formatTimestamp(
                            started
                        )
                    )}
                            </td>

                            <td style="font-family:'JetBrains Mono',monospace; font-size:12px; color:var(--tbx-text-muted);">
                                ${escapeHTML(
                        formatTimestamp(
                            ended
                        )
                    )}
                            </td>

                            <td style="font-family:'JetBrains Mono',monospace;">
                                ${participants}
                            </td>

                            <td>
                                ${alertsPill}
                            </td>

                        </tr>

                    `;

                }
            )
            .join("");

}


/* ================================================================
   TABS
================================================================ */

function switchTab(tabName) {

    const historyTab = document.getElementById("tabHistory");
    const incidentsTab = document.getElementById("tabIncidents");
    const callsTab = document.getElementById("tabCalls");
    const buttons = document.querySelectorAll("#dashTabs .tab-btn");

    if (historyTab) {
        historyTab.style.display = tabName === "history" ? "block" : "none";
        historyTab.classList.toggle("active", tabName === "history");
    }

    if (incidentsTab) {
        incidentsTab.style.display = tabName === "incidents" ? "block" : "none";
        incidentsTab.classList.toggle("active", tabName === "incidents");
    }

    if (callsTab) {
        callsTab.style.display = tabName === "calls" ? "block" : "none";
        callsTab.classList.toggle("active", tabName === "calls");
    }

    buttons.forEach(button => {
        button.classList.toggle("active", button.dataset.tab === tabName);
    });

}


/* ================================================================
   DATE / TIME FORMATTING
================================================================ */

function formatTimestamp(
    value
) {

    if (!value) {
        return "—";
    }


    const date =
        new Date(value);


    if (
        Number.isNaN(
            date.getTime()
        )
    ) {

        return String(value);

    }


    return date.toLocaleString(
        undefined,
        {
            year: "numeric",
            month: "2-digit",
            day: "2-digit",
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit"
        }
    );

}


function formatShortTime(
    value
) {

    if (!value) {
        return "—";
    }


    const date =
        new Date(value);


    if (
        Number.isNaN(
            date.getTime()
        )
    ) {

        return String(value)
            .slice(-8);

    }


    return date.toLocaleTimeString(
        undefined,
        {
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit"
        }
    );

}


/* ================================================================
   HTML ESCAPE
================================================================ */

function escapeHTML(value) {

    return String(value)

        .replaceAll(
            "&",
            "&amp;"
        )

        .replaceAll(
            "<",
            "&lt;"
        )

        .replaceAll(
            ">",
            "&gt;"
        )

        .replaceAll(
            '"',
            "&quot;"
        )

        .replaceAll(
            "'",
            "&#039;"
        );

}


/* ================================================================
   DASHBOARD MESSAGE
================================================================ */

function showDashboardMessage(
    message,
    type = "success"
) {

    /*
     * Remove previous dashboard message.
     */

    const oldMessage =
        document.getElementById(
            "dashboardMessage"
        );


    if (oldMessage) {
        oldMessage.remove();
    }


    const messageBox =
        document.createElement(
            "div"
        );


    messageBox.id =
        "dashboardMessage";


    const isError =
        type === "error";


    messageBox.style.position =
        "fixed";


    messageBox.style.top =
        "90px";


    messageBox.style.right =
        "24px";


    messageBox.style.zIndex =
        "99999";


    messageBox.style.maxWidth =
        "420px";


    messageBox.style.padding =
        "14px 18px";


    messageBox.style.borderRadius =
        "12px";


    messageBox.style.fontSize =
        "14px";


    messageBox.style.fontWeight =
        "600";


    messageBox.style.boxShadow =
        "0 15px 40px rgba(0,0,0,.35)";


    messageBox.style.border =
        "1px solid rgba(255,255,255,.10)";


    if (isError) {

        messageBox.style.background =
            "rgba(127,29,29,.95)";

        messageBox.style.color =
            "#fecaca";

    } else {

        messageBox.style.background =
            "rgba(6,78,59,.95)";

        messageBox.style.color =
            "#a7f3d0";

    }


    messageBox.textContent =
        isError
            ? `❌ ${message}`
            : `✅ ${message}`;


    document.body.appendChild(
        messageBox
    );


    setTimeout(
        () => {

            if (messageBox) {
                messageBox.remove();
            }

        },
        3500
    );

}


/* ================================================================
   PAGE CLEANUP
================================================================ */

window.addEventListener(
    "beforeunload",
    function () {

        if (distributionChart) {

            distributionChart.destroy();

            distributionChart = null;

        }


        if (timelineChart) {

            timelineChart.destroy();

            timelineChart = null;

        }

    }
);
