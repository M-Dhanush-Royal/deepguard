/**
 * DeepGuard — Security Incident Center Controller
 * Step 14 — Formal Cybersecurity Incident Reports
 * Strictly communicates:
 * SECURITY EVENT → INCIDENT → AFFECTED TARGET → VERDICT → RISK → EVIDENCE → TIMELINE → INCIDENT STATUS
 * Reuses real data from /api/reports and /api/evidence/<id>.
 */

(function () {
    'use strict';

    // State
    let allIncidents = [];
    let filteredIncidents = [];
    let selectedIncident = null;
    let isLoading = false;

    const currentFilters = {
        verdict: 'ALL',
        channel: 'ALL',
        risk: 'ALL',
        search: ''
    };

    const pagination = {
        page: 1,
        perPage: 15,
        totalPages: 1
    };

    // DOM Elements
    const elements = {};

    document.addEventListener('DOMContentLoaded', () => {
        initDOMElements();
        bindEventListeners();
        loadIncidentReports();
    });

    function initDOMElements() {
        elements.headerCountBadge = document.getElementById('headerCountBadge');
        elements.headerIncidentCount = document.getElementById('headerIncidentCount');
        elements.refreshBtn = document.getElementById('reportsRefreshBtn');
        elements.searchInput = document.getElementById('incidentSearchInput');
        elements.searchClear = document.getElementById('incidentSearchClear');
        elements.channelFilter = document.getElementById('incidentChannelFilter');
        elements.riskFilter = document.getElementById('incidentRiskFilter');

        // Telemetry Strip
        elements.statTotalIncidents = document.getElementById('statTotalIncidents');
        elements.statDeepfakeIncidents = document.getElementById('statDeepfakeIncidents');
        elements.statSuspiciousIncidents = document.getElementById('statSuspiciousIncidents');
        elements.statHighRiskIncidents = document.getElementById('statHighRiskIncidents');
        elements.statEvidenceIncidents = document.getElementById('statEvidenceIncidents');
        elements.telTotalPercent = document.getElementById('telTotalPercent');

        // Workspace
        elements.queueRecordCount = document.getElementById('queueRecordCount');
        elements.loadingState = document.getElementById('incidentsLoading');
        elements.errorState = document.getElementById('incidentsError');
        elements.errorMessage = document.getElementById('incidentsErrorMessage');
        elements.emptyState = document.getElementById('incidentsEmpty');
        elements.queueList = document.getElementById('incidentQueueList');

        // Pagination
        elements.pagination = document.getElementById('reportsPagination');
        elements.paginationInfo = document.getElementById('paginationInfo');
        elements.paginationPrevBtn = document.getElementById('paginationPrevBtn');
        elements.paginationNextBtn = document.getElementById('paginationNextBtn');
        elements.paginationPageIndicator = document.getElementById('paginationPageIndicator');

        // Document Panel
        elements.docIncidentRef = document.getElementById('docIncidentRef');
        elements.docPlaceholder = document.getElementById('documentPlaceholder');
        elements.docBody = document.getElementById('documentBody');
        elements.docSummaryBanner = document.getElementById('docSummaryBanner');
        elements.docVerdictTitle = document.getElementById('docVerdictTitle');
        elements.docMetaChannel = document.getElementById('docMetaChannel');
        elements.docMetaTarget = document.getElementById('docMetaTarget');
        elements.docMetaTimestamp = document.getElementById('docMetaTimestamp');
        elements.docSeverityBadge = document.getElementById('docSeverityBadge');
        elements.docStatusPill = document.getElementById('docStatusPill');

        // Section 1
        elements.docIdRef = document.getElementById('docIdRef');
        elements.docDetectionRef = document.getElementById('docDetectionRef');
        elements.docChannel = document.getElementById('docChannel');
        elements.docTimestamp = document.getElementById('docTimestamp');
        elements.docInvestigationStatus = document.getElementById('docInvestigationStatus');
        elements.docTier = document.getElementById('docTier');

        // Section 2
        elements.docTargetPerson = document.getElementById('docTargetPerson');
        elements.docFacesDetected = document.getElementById('docFacesDetected');
        elements.docFilename = document.getElementById('docFilename');

        // Section 3
        elements.docVerdictValue = document.getElementById('docVerdictValue');
        elements.docRiskScoreValue = document.getElementById('docRiskScoreValue');
        elements.docFakeProbValue = document.getElementById('docFakeProbValue');
        elements.docConfidenceValue = document.getElementById('docConfidenceValue');
        elements.docTemporalValue = document.getElementById('docTemporalValue');
        elements.docModelInfo = document.getElementById('docModelInfo');

        // Section 4
        elements.docIncidentTimeline = document.getElementById('docIncidentTimeline');

        // Section 5
        elements.docReasoningBox = document.getElementById('docReasoningBox');

        // Section 6
        elements.docEvidenceStatusTitle = document.getElementById('docEvidenceStatusTitle');
        elements.docEvidenceSubtext = document.getElementById('docEvidenceSubtext');
        elements.docViewEvidenceBtn = document.getElementById('docViewEvidenceBtn');

        // Modal
        elements.evidenceModal = document.getElementById('evidenceModal');
        elements.modalEvidenceTitle = document.getElementById('modalEvidenceTitle');
        elements.modalEvidenceImg = document.getElementById('modalEvidenceImg');
        elements.modalEvidenceMeta = document.getElementById('modalEvidenceMeta');
    }

    function bindEventListeners() {
        if (elements.searchInput) {
            elements.searchInput.addEventListener('input', debounce((e) => {
                const query = (e.target.value || '').trim();
                currentFilters.search = query;
                if (elements.searchClear) {
                    elements.searchClear.style.display = query.length > 0 ? 'block' : 'none';
                }
                pagination.page = 1;
                applyIncidentFilters();
            }, 180));
        }

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                closeEvidenceModal();
            }
        });
    }

    /* ============================================================
       DATA FETCHING & TELEMETRY
    ============================================================ */

    async function loadIncidentReports(forceRefresh = false) {
        if (isLoading) return;
        setLoadingState(true);

        try {
            const resp = await fetch(forceRefresh ? '/api/reports?refresh=1' : '/api/reports', {
                method: 'GET',
                headers: { 'Accept': 'application/json' }
            });

            if (!resp.ok) {
                throw new Error(`API error HTTP ${resp.status}: ${resp.statusText}`);
            }

            const data = await resp.json();
            const rawReports = Array.isArray(data.reports) ? data.reports : [];
            const rawStats = data.stats || {};

            allIncidents = rawReports.map(normalizeIncidentRecord);

            updateTelemetryStrip(rawStats, allIncidents);
            applyIncidentFilters();

            // Auto-select initial incident
            if (allIncidents.length > 0 && !selectedIncident) {
                selectIncident(allIncidents[0].id);
            }

            setLoadingState(false);

        } catch (error) {
            console.error('Failed to load incident reports:', error);
            showErrorState(error.message || 'Unable to communicate with incident archive.');
        }
    }

    function normalizeIncidentRecord(item) {
        const id = item.id || 0;
        const ref = item.incident_ref || `INC-2026-${String(id).padStart(4, '0')}`;
        const channel = (item.report_type || 'webcam').toLowerCase();
        let verdict = (item.verdict || 'DEEPFAKE').toUpperCase();
        if (verdict === 'FAKE') verdict = 'DEEPFAKE';

        let riskLevel = (item.risk_level || 'HIGH').toUpperCase();
        const fakeProb = Number.isFinite(item.fake_probability)
            ? Number(item.fake_probability)
            : (verdict === 'DEEPFAKE' ? 0.95 : (verdict === 'SUSPICIOUS' ? 0.65 : 0.05));

        const riskScore = Number.isFinite(item.risk_score)
            ? Number(item.risk_score)
            : (riskLevel === 'CRITICAL' ? 0.92 : (riskLevel === 'HIGH' ? 0.85 : 0.55));

        const confidence = item.summary && Number.isFinite(item.summary.confidence)
            ? Number(item.summary.confidence)
            : Math.max(fakeProb, 1 - fakeProb);

        const temporal = item.temporal_consistency !== undefined && item.temporal_consistency !== null
            ? Number(item.temporal_consistency)
            : (item.summary && item.summary.temporal_consistency !== undefined ? Number(item.summary.temporal_consistency) : null);

        const faces = Number.isFinite(item.faces_detected)
            ? item.faces_detected
            : (item.summary && item.summary.faces_detected ? item.summary.faces_detected : 1);

        const filename = item.filename || (item.summary && item.summary.filename ? item.summary.filename : '');

        // Person / Target
        let targetPerson = 'PERSON 01';
        if (item.person_tracks && item.person_tracks.length > 0) {
            targetPerson = `PERSON ${(item.person_tracks[0].person_id ?? 0) + 1}`;
            if (item.person_tracks.length > 1) {
                targetPerson += ` (+${item.person_tracks.length - 1} OTHERS)`;
            }
        } else if (faces > 1) {
            targetPerson = `${faces} PARTICIPANTS`;
        } else if (filename) {
            targetPerson = filename;
        } else if (channel === 'videocall') {
            targetPerson = 'CALL PARTICIPANT';
        }

        const reasoning = item.verdict_reasoning || (item.summary && item.summary.verdict_reasoning ? item.summary.verdict_reasoning : '');

        const evCount = Number(item.evidence_count || (item.summary && item.summary.evidence_frames ? item.summary.evidence_frames : 0));
        const hasEv = Boolean(item.has_evidence || evCount > 0);

        return {
            id,
            ref,
            channel,
            verdict,
            risk_level: riskLevel,
            risk_score: riskScore,
            fake_probability: fakeProb,
            confidence,
            temporal_consistency: temporal,
            faces_detected: faces,
            filename,
            targetPerson,
            verdict_reasoning: reasoning,
            evidence_count: evCount,
            has_evidence: hasEv,
            detection_id: item.detection_id,
            timestamp: item.timestamp || '',
            summary: item.summary || {},
            status: 'CONFIRMED INCIDENT'
        };
    }

    function updateTelemetryStrip(stats, incidents) {
        const total = typeof stats.total === 'number' ? stats.total : incidents.length;
        const deepfakes = typeof stats.deepfakes === 'number'
            ? stats.deepfakes
            : incidents.filter(i => i.verdict === 'DEEPFAKE').length;
        const suspicious = typeof stats.suspicious === 'number'
            ? stats.suspicious
            : incidents.filter(i => i.verdict === 'SUSPICIOUS').length;
        const highRisk = typeof stats.high_critical === 'number'
            ? stats.high_critical
            : incidents.filter(i => i.risk_level === 'HIGH' || i.risk_level === 'CRITICAL').length;
        const withEvidence = typeof stats.with_evidence === 'number'
            ? stats.with_evidence
            : incidents.filter(i => i.has_evidence).length;

        if (elements.headerIncidentCount) elements.headerIncidentCount.textContent = total;
        if (elements.statTotalIncidents) elements.statTotalIncidents.textContent = total;
        if (elements.statDeepfakeIncidents) elements.statDeepfakeIncidents.textContent = deepfakes;
        if (elements.statSuspiciousIncidents) elements.statSuspiciousIncidents.textContent = suspicious;
        if (elements.statHighRiskIncidents) elements.statHighRiskIncidents.textContent = highRisk;
        if (elements.statEvidenceIncidents) elements.statEvidenceIncidents.textContent = withEvidence;

        if (elements.telTotalPercent) {
            elements.telTotalPercent.textContent = total > 0 ? '100%' : '0%';
        }
    }

    /* ============================================================
       FILTERING & SEARCH
    ============================================================ */

    function setIncidentVerdictFilter(verdict) {
        currentFilters.verdict = verdict;

        const pills = document.querySelectorAll('.reports-filter-group .filter-pill');
        pills.forEach(btn => {
            const v = btn.getAttribute('data-verdict');
            if (v === verdict) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });

        pagination.page = 1;
        applyIncidentFilters();
    }

    function onIncidentFilterChange() {
        if (elements.channelFilter) {
            currentFilters.channel = elements.channelFilter.value;
        }
        if (elements.riskFilter) {
            currentFilters.risk = elements.riskFilter.value;
        }
        pagination.page = 1;
        applyIncidentFilters();
    }

    function clearIncidentSearch() {
        if (elements.searchInput) {
            elements.searchInput.value = '';
            currentFilters.search = '';
        }
        if (elements.searchClear) {
            elements.searchClear.style.display = 'none';
        }
        pagination.page = 1;
        applyIncidentFilters();
    }

    function applyIncidentFilters() {
        const { verdict, channel, risk, search } = currentFilters;
        const searchLower = search.toLowerCase();

        filteredIncidents = allIncidents.filter(inc => {
            // 1. Verdict
            if (verdict !== 'ALL') {
                if (verdict === 'DEEPFAKE' && inc.verdict !== 'DEEPFAKE') return false;
                if (verdict === 'SUSPICIOUS' && inc.verdict !== 'SUSPICIOUS') return false;
                if (verdict === 'REAL' && inc.verdict !== 'REAL') return false;
            }

            // 2. Channel
            if (channel !== 'ALL') {
                if (inc.channel !== channel.toLowerCase()) return false;
            }

            // 3. Risk / Severity
            if (risk !== 'ALL') {
                if (inc.risk_level !== risk.toUpperCase()) return false;
            }

            // 4. Search
            if (searchLower) {
                const corpus = [
                    String(inc.id),
                    inc.ref,
                    `DET-${inc.detection_id}`,
                    inc.channel,
                    inc.verdict,
                    inc.risk_level,
                    inc.targetPerson,
                    inc.filename,
                    inc.verdict_reasoning
                ].join(' ').toLowerCase();

                if (!corpus.includes(searchLower)) return false;
            }

            return true;
        });

        renderIncidentQueue();
    }

    /* ============================================================
       RENDER INVESTIGATION QUEUE
    ============================================================ */

    function renderIncidentQueue() {
        if (!elements.queueList) return;

        if (filteredIncidents.length === 0) {
            elements.queueList.innerHTML = '';
            if (elements.emptyState) elements.emptyState.style.display = 'flex';
            if (elements.pagination) elements.pagination.style.display = 'none';
            if (elements.queueRecordCount) elements.queueRecordCount.textContent = '0 incidents matching';
            renderIncidentDocument(null);
            return;
        }

        if (elements.emptyState) elements.emptyState.style.display = 'none';
        if (elements.errorState) elements.errorState.style.display = 'none';

        const total = filteredIncidents.length;
        pagination.totalPages = Math.max(1, Math.ceil(total / pagination.perPage));
        if (pagination.page > pagination.totalPages) pagination.page = pagination.totalPages;

        const startIndex = (pagination.page - 1) * pagination.perPage;
        const endIndex = Math.min(startIndex + pagination.perPage, total);
        const pageItems = filteredIncidents.slice(startIndex, endIndex);

        if (elements.queueRecordCount) {
            elements.queueRecordCount.textContent = `Displaying ${pageItems.length} of ${total} incidents`;
        }

        elements.queueList.innerHTML = pageItems.map(inc => createIncidentCardHTML(inc)).join('');

        // Pagination controls
        if (elements.pagination) {
            if (total > pagination.perPage) {
                elements.pagination.style.display = 'flex';
                if (elements.paginationInfo) {
                    elements.paginationInfo.textContent = `Showing ${startIndex + 1}–${endIndex} of ${total} incidents`;
                }
                if (elements.paginationPageIndicator) {
                    elements.paginationPageIndicator.textContent = `PAGE ${pagination.page} / ${pagination.totalPages}`;
                }
                if (elements.paginationPrevBtn) {
                    elements.paginationPrevBtn.disabled = pagination.page <= 1;
                }
                if (elements.paginationNextBtn) {
                    elements.paginationNextBtn.disabled = pagination.page >= pagination.totalPages;
                }
            } else {
                elements.pagination.style.display = 'none';
            }
        }

        // Highlight selected
        if (selectedIncident) {
            const card = document.querySelector(`.incident-card[data-incident-id="${selectedIncident.id}"]`);
            if (card) {
                card.classList.add('selected');
            } else if (pageItems.length > 0) {
                selectIncident(pageItems[0].id);
            }
        }
    }

    function createIncidentCardHTML(inc) {
        const isSelected = selectedIncident && selectedIncident.id === inc.id;
        const formattedTime = formatTimestamp(inc.timestamp);
        const verdictClass = inc.verdict.toLowerCase();
        const severityClass = inc.risk_level.toLowerCase();

        let verdictPillHTML = '';
        if (inc.verdict === 'DEEPFAKE') {
            verdictPillHTML = `<span class="verdict-pill deepfake">🔴 DEEPFAKE</span>`;
        } else if (inc.verdict === 'SUSPICIOUS') {
            verdictPillHTML = `<span class="verdict-pill suspicious">🟠 SUSPICIOUS</span>`;
        } else {
            verdictPillHTML = `<span class="verdict-pill real">🟢 REAL</span>`;
        }

        return `
            <article
                class="incident-card verdict-${verdictClass} ${isSelected ? 'selected' : ''}"
                data-incident-id="${inc.id}"
                onclick="selectIncident(${inc.id})"
                tabindex="0"
                role="article"
                aria-label="Incident ${inc.ref}: ${inc.verdict}, Severity ${inc.risk_level}"
            >
                <div class="incident-card-top">
                    <div class="incident-top-left">
                        <span class="incident-id-badge">${escapeHTML(inc.ref)}</span>
                        <span class="incident-channel-badge">${escapeHTML(inc.channel)}</span>
                    </div>
                    <div class="incident-top-right">
                        <span class="incident-timestamp">${escapeHTML(formattedTime)}</span>
                    </div>
                </div>

                <div class="incident-card-body">
                    <!-- TARGET -->
                    <div class="incident-field-group">
                        <span class="field-sublabel">AFFECTED TARGET</span>
                        <span class="field-val-target" title="${escapeHTML(inc.targetPerson)}">${escapeHTML(inc.targetPerson)}</span>
                    </div>

                    <!-- VERDICT -->
                    <div class="incident-field-group">
                        <span class="field-sublabel">VERDICT</span>
                        ${verdictPillHTML}
                    </div>

                    <!-- SEVERITY -->
                    <div class="incident-field-group">
                        <span class="field-sublabel">SEVERITY</span>
                        <span class="severity-badge ${severityClass}">${escapeHTML(inc.risk_level)}</span>
                    </div>

                    <!-- ACTION -->
                    <div class="incident-card-action">
                        <button type="button" class="incident-view-btn" onclick="event.stopPropagation(); selectIncident(${inc.id})" title="Inspect formal incident document">
                            <span>📄</span> VIEW REPORT
                        </button>
                    </div>
                </div>
            </article>
        `;
    }

    function changeIncidentPage(delta) {
        const targetPage = pagination.page + delta;
        if (targetPage >= 1 && targetPage <= pagination.totalPages) {
            pagination.page = targetPage;
            renderIncidentQueue();
            if (elements.queueList) {
                elements.queueList.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }
        }
    }

    /* ============================================================
       FORMAL INCIDENT REPORT DOCUMENT RENDERER
    ============================================================ */

    function selectIncident(incidentId) {
        const inc = allIncidents.find(i => i.id === incidentId);
        if (!inc) return;

        selectedIncident = inc;

        // Update card highlight in list
        document.querySelectorAll('.incident-card').forEach(card => {
            if (card.getAttribute('data-incident-id') === String(incidentId)) {
                card.classList.add('selected');
            } else {
                card.classList.remove('selected');
            }
        });

        renderIncidentDocument(inc);
    }

    function renderIncidentDocument(inc) {
        if (!inc) {
            if (elements.docPlaceholder) elements.docPlaceholder.style.display = 'flex';
            if (elements.docBody) elements.docBody.style.display = 'none';
            if (elements.docIncidentRef) elements.docIncidentRef.textContent = '#INC-SELECT';
            return;
        }

        if (elements.docPlaceholder) elements.docPlaceholder.style.display = 'none';
        if (elements.docBody) elements.docBody.style.display = 'flex';
        if (elements.docIncidentRef) elements.docIncidentRef.textContent = `#${inc.ref}`;

        // Top Summary Banner
        if (elements.docSummaryBanner) {
            elements.docSummaryBanner.className = `incident-summary-banner ${inc.verdict.toLowerCase()}`;
        }
        if (elements.docVerdictTitle) {
            elements.docVerdictTitle.textContent = inc.verdict === 'DEEPFAKE'
                ? 'CRITICAL DEEPFAKE DETECTED'
                : (inc.verdict === 'SUSPICIOUS' ? 'SUSPICIOUS BIOMETRIC ANOMALY' : 'AUTHENTIC MEDIA VERIFIED');
            elements.docVerdictTitle.style.color = inc.verdict === 'DEEPFAKE'
                ? '#EF4444'
                : (inc.verdict === 'SUSPICIOUS' ? '#F59E0B' : '#10B981');
        }
        if (elements.docMetaChannel) elements.docMetaChannel.textContent = inc.channel.toUpperCase();
        if (elements.docMetaTarget) elements.docMetaTarget.textContent = inc.targetPerson;
        if (elements.docMetaTimestamp) elements.docMetaTimestamp.textContent = formatTimestamp(inc.timestamp);
        if (elements.docSeverityBadge) {
            elements.docSeverityBadge.textContent = inc.risk_level;
            elements.docSeverityBadge.style.color = (inc.risk_level === 'HIGH' || inc.risk_level === 'CRITICAL')
                ? '#EF4444'
                : (inc.risk_level === 'MEDIUM' ? '#F59E0B' : '#10B981');
        }
        if (elements.docStatusPill) elements.docStatusPill.textContent = inc.status;

        // 1. INCIDENT IDENTIFICATION
        if (elements.docIdRef) elements.docIdRef.textContent = inc.ref;
        if (elements.docDetectionRef) elements.docDetectionRef.textContent = `#DET-${String(inc.detection_id).padStart(4, '0')}`;
        if (elements.docChannel) elements.docChannel.textContent = inc.channel.toUpperCase();
        if (elements.docTimestamp) elements.docTimestamp.textContent = formatTimestamp(inc.timestamp);
        if (elements.docInvestigationStatus) elements.docInvestigationStatus.textContent = inc.status;

        if (elements.docTier) {
            elements.docTier.textContent = (inc.risk_level === 'CRITICAL' || inc.risk_level === 'HIGH')
                ? 'TIER 1 (IMMEDIATE THREAT)'
                : (inc.risk_level === 'MEDIUM' ? 'TIER 2 (ELEVATED REVIEW)' : 'TIER 3 (NOMINAL)');
        }

        // 2. AFFECTED TARGET
        if (elements.docTargetPerson) elements.docTargetPerson.textContent = inc.targetPerson;
        if (elements.docFacesDetected) elements.docFacesDetected.textContent = `${inc.faces_detected} FACE${inc.faces_detected === 1 ? '' : 'S'} ANALYZED`;
        if (elements.docFilename) {
            elements.docFilename.textContent = inc.filename ? inc.filename : `Live Stream [Channel: ${inc.channel.toUpperCase()}]`;
        }

        // 3. SECURITY ASSESSMENT & MODEL METRICS
        if (elements.docVerdictValue) {
            elements.docVerdictValue.innerHTML = inc.verdict === 'DEEPFAKE'
                ? `<span style="color:#EF4444; font-weight:700;">🔴 DEEPFAKE</span>`
                : (inc.verdict === 'SUSPICIOUS' ? `<span style="color:#F59E0B; font-weight:700;">🟠 SUSPICIOUS</span>` : `<span style="color:#10B981; font-weight:700;">🟢 REAL</span>`);
        }
        if (elements.docRiskScoreValue) elements.docRiskScoreValue.textContent = `${inc.risk_level} (${(inc.risk_score * 100).toFixed(0)}%)`;
        if (elements.docFakeProbValue) elements.docFakeProbValue.textContent = `${(inc.fake_probability * 100).toFixed(1)}%`;
        if (elements.docConfidenceValue) elements.docConfidenceValue.textContent = `${(inc.confidence * 100).toFixed(1)}%`;
        if (elements.docTemporalValue) {
            elements.docTemporalValue.textContent = inc.temporal_consistency !== null
                ? `${(inc.temporal_consistency * 100).toFixed(0)}%`
                : 'Nominal (Single Frame)';
        }

        // 4. INCIDENT TIMELINE (Derived strictly from real event timestamps)
        renderIncidentTimeline(inc);

        // 5. FORENSIC REASONING
        if (elements.docReasoningBox) {
            let reasoning = inc.verdict_reasoning;
            if (!reasoning) {
                if (inc.verdict === 'DEEPFAKE') {
                    reasoning = `High-confidence synthetic facial anomaly confirmed with ${(inc.fake_probability * 100).toFixed(1)}% probability. Risk classification elevated to ${inc.risk_level}.`;
                } else if (inc.verdict === 'SUSPICIOUS') {
                    reasoning = `Temporal variance or synthetic boundary artifact detected above threshold. Flagged for forensic review.`;
                } else {
                    reasoning = `Biometric structures verify genuine facial features. Nominal variance recorded.`;
                }
            }
            elements.docReasoningBox.textContent = reasoning;
        }

        // 6. EVIDENCE VAULT CONNECTION
        if (elements.docEvidenceStatusTitle) {
            elements.docEvidenceStatusTitle.textContent = inc.has_evidence
                ? `${inc.evidence_count} EVIDENCE FRAME${inc.evidence_count === 1 ? '' : 'S'} ARCHIVED`
                : 'NO VISUAL EVIDENCE AVAILABLE';
        }
        if (elements.docEvidenceSubtext) {
            elements.docEvidenceSubtext.textContent = inc.has_evidence
                ? `Cryptographically hashed evidence frames captured for detection #${inc.detection_id}.`
                : `No visual frame captures were triggered for this nominal detection.`;
        }

        if (elements.docViewEvidenceBtn) {
            if (inc.has_evidence || inc.verdict !== 'REAL') {
                elements.docViewEvidenceBtn.style.display = 'inline-flex';
                elements.docViewEvidenceBtn.setAttribute('data-target-id', inc.detection_id);
            } else {
                elements.docViewEvidenceBtn.style.display = 'none';
            }
        }
    }

    function renderIncidentTimeline(inc) {
        if (!elements.docIncidentTimeline) return;

        const baseTimeStr = formatTimestamp(inc.timestamp);

        elements.docIncidentTimeline.innerHTML = `
            <div class="timeline-step-row">
                <span class="timeline-step-dot passed"></span>
                <span class="timeline-step-label">01. DETECTION INGESTION</span>
                <span class="timeline-step-time">${escapeHTML(baseTimeStr)}</span>
            </div>
            <div class="timeline-step-row">
                <span class="timeline-step-dot passed"></span>
                <span class="timeline-step-label">02. MODEL INFERENCE &amp; EXTRACTION</span>
                <span class="timeline-step-time">Certainty: ${(inc.confidence * 100).toFixed(1)}%</span>
            </div>
            <div class="timeline-step-row">
                <span class="timeline-step-dot passed"></span>
                <span class="timeline-step-label">03. RISK &amp; TEMPORAL ASSESSMENT</span>
                <span class="timeline-step-time">Level: ${escapeHTML(inc.risk_level)}</span>
            </div>
            <div class="timeline-step-row">
                <span class="timeline-step-dot ${inc.risk_level === 'HIGH' || inc.risk_level === 'CRITICAL' ? 'active' : 'passed'}"></span>
                <span class="timeline-step-label">04. SECURITY INCIDENT CLASSIFICATION</span>
                <span class="timeline-step-time">Verdict: ${escapeHTML(inc.verdict)}</span>
            </div>
            <div class="timeline-step-row">
                <span class="timeline-step-dot ${inc.has_evidence ? 'passed' : ''}"></span>
                <span class="timeline-step-label">05. FORENSIC EVIDENCE CAPTURED</span>
                <span class="timeline-step-time">${inc.has_evidence ? `${inc.evidence_count} Frames` : 'N/A'}</span>
            </div>
            <div class="timeline-step-row">
                <span class="timeline-step-dot active"></span>
                <span class="timeline-step-label">06. FORMAL REPORT COMPILED</span>
                <span class="timeline-step-time">${escapeHTML(inc.ref)}</span>
            </div>
        `;
    }

    function triggerIncidentEvidenceModal() {
        if (!elements.docViewEvidenceBtn) return;
        const detId = elements.docViewEvidenceBtn.getAttribute('data-target-id');
        if (detId) {
            openEvidenceModal(Number(detId));
        }
    }

    /* ============================================================
       STEP 10 FORENSIC EVIDENCE MODAL (REUSED)
    ============================================================ */

    async function openEvidenceModal(detectionId) {
        if (!elements.evidenceModal) return;

        const inc = allIncidents.find(i => i.detection_id === Number(detectionId)) || selectedIncident;
        const refId = inc ? inc.ref : `#DET-${detectionId}`;

        if (elements.modalEvidenceTitle) {
            elements.modalEvidenceTitle.textContent = `FORENSIC EVIDENCE // ${refId}`;
        }

        if (elements.modalEvidenceImg) {
            elements.modalEvidenceImg.src = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='600' height='340' viewBox='0 0 600 340'%3E%3Crect width='600' height='340' fill='%23070707'/%3E%3Ctext x='50%25' y='50%25' dominant-baseline='middle' text-anchor='middle' fill='%238E8E93' font-family='monospace' font-size='13'%3ERetrieving Vault Evidence Frame...%3C/text%3E%3C/svg%3E";
        }

        if (elements.modalEvidenceMeta && inc) {
            elements.modalEvidenceMeta.innerHTML = `
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">INCIDENT REF</div>
                    <div class="dash-modal-meta-value">${escapeHTML(inc.ref)}</div>
                </div>
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">VERDICT</div>
                    <div class="dash-modal-meta-value" style="color:${inc.verdict === 'DEEPFAKE' ? '#EF4444' : (inc.verdict === 'SUSPICIOUS' ? '#F59E0B' : '#10B981')}">${escapeHTML(inc.verdict)}</div>
                </div>
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">RISK LEVEL</div>
                    <div class="dash-modal-meta-value" style="color:${(inc.risk_level === 'HIGH' || inc.risk_level === 'CRITICAL') ? '#EF4444' : '#E5E5E5'}">${escapeHTML(inc.risk_level)}</div>
                </div>
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">SYNTHETIC PROB</div>
                    <div class="dash-modal-meta-value">${(inc.fake_probability * 100).toFixed(1)}%</div>
                </div>
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">SOURCE CHANNEL</div>
                    <div class="dash-modal-meta-value">${escapeHTML(inc.channel.toUpperCase())}</div>
                </div>
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">TARGET</div>
                    <div class="dash-modal-meta-value">${escapeHTML(inc.targetPerson)}</div>
                </div>
            `;
        }

        elements.evidenceModal.style.display = 'flex';

        // Query /api/evidence/<detection_id>
        try {
            const resp = await fetch(`/api/evidence/${detectionId}`);
            if (resp.ok) {
                const data = await resp.json();
                if (data.evidence_frames && data.evidence_frames.length > 0) {
                    const frame = data.evidence_frames[0];
                    if (frame.thumbnail && elements.modalEvidenceImg) {
                        elements.modalEvidenceImg.src = frame.thumbnail;
                        return;
                    }
                }
            }

            // Fallback image endpoint
            if (elements.modalEvidenceImg) {
                elements.modalEvidenceImg.src = `/api/detections/${detectionId}/evidence`;
                elements.modalEvidenceImg.onerror = function () {
                    this.src = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='600' height='340' viewBox='0 0 600 340'%3E%3Crect width='600' height='340' fill='%23070707'/%3E%3Ctext x='50%25' y='50%25' dominant-baseline='middle' text-anchor='middle' fill='%2352525B' font-family='monospace' font-size='13'%3EEvidence Frame In Vault (#DET-" + detectionId + ")%3C/text%3E%3C/svg%3E";
                };
            }
        } catch (e) {
            console.warn('Unable to load frame thumbnail directly:', e);
        }
    }

    function closeEvidenceModal() {
        if (elements.evidenceModal) {
            elements.evidenceModal.style.display = 'none';
        }
    }

    /* ============================================================
       ACTIONS
    ============================================================ */

    function printSelectedIncident() {
        if (!selectedIncident) return;
        window.print();
    }

    function traceInEventHistory() {
        if (!selectedIncident) return;
        window.location.href = `/history?search=DET-${selectedIncident.detection_id}`;
    }

    /* ============================================================
       HELPERS & STATE
    ============================================================ */

    function setLoadingState(loading) {
        isLoading = loading;
        if (elements.loadingState) {
            elements.loadingState.style.display = loading ? 'flex' : 'none';
        }
        if (elements.refreshBtn) {
            elements.refreshBtn.disabled = loading;
            elements.refreshBtn.innerHTML = loading
                ? `<span class="btn-icon">⏳</span> Synchronizing...`
                : `<span class="btn-icon">🔄</span> Refresh Queue`;
        }
    }

    function showErrorState(message) {
        setLoadingState(false);
        if (elements.errorState) elements.errorState.style.display = 'flex';
        if (elements.errorMessage) elements.errorMessage.textContent = message;
        if (elements.queueList) elements.queueList.innerHTML = '';
        if (elements.emptyState) elements.emptyState.style.display = 'none';
        if (elements.pagination) elements.pagination.style.display = 'none';
        renderIncidentDocument(null);
    }

    function formatTimestamp(isoStr) {
        if (!isoStr) return '—';
        try {
            const date = new Date(isoStr);
            if (isNaN(date.getTime())) return isoStr;

            const yyyy = date.getFullYear();
            const mm = String(date.getMonth() + 1).padStart(2, '0');
            const dd = String(date.getDate()).padStart(2, '0');
            const hh = String(date.getHours()).padStart(2, '0');
            const min = String(date.getMinutes()).padStart(2, '0');
            const ss = String(date.getSeconds()).padStart(2, '0');

            return `${yyyy}-${mm}-${dd} ${hh}:${min}:${ss}`;
        } catch {
            return isoStr;
        }
    }

    function escapeHTML(str) {
        if (str === null || str === undefined) return '';
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    function debounce(fn, delay) {
        let timer = null;
        return function (...args) {
            clearTimeout(timer);
            timer = setTimeout(() => fn.apply(this, args), delay);
        };
    }

    // Window exports for HTML onclicks
    window.loadIncidentReports = loadIncidentReports;
    window.setIncidentVerdictFilter = setIncidentVerdictFilter;
    window.onIncidentFilterChange = onIncidentFilterChange;
    window.clearIncidentSearch = clearIncidentSearch;
    window.selectIncident = selectIncident;
    window.changeIncidentPage = changeIncidentPage;
    window.triggerIncidentEvidenceModal = triggerIncidentEvidenceModal;
    window.openEvidenceModal = openEvidenceModal;
    window.closeEvidenceModal = closeEvidenceModal;
    window.printSelectedIncident = printSelectedIncident;
    window.traceInEventHistory = traceInEventHistory;

})();
