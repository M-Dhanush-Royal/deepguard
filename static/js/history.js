/**
 * DeepGuard — Forensic Security History Controller
 * Step 13 — Cyber-Forensic Event Timeline
 * Strictly communicates:
 * DETECTION EVENT → PERSON → VERDICT → RISK → TIMESTAMP → EVIDENCE → INCIDENT
 * Consumes real data from /api/history and /api/evidence/<id>.
 */

(function () {
    'use strict';

    // Application State
    let allEvents = [];
    let filteredEvents = [];
    let selectedEventId = null;
    let isLoading = false;

    const currentFilters = {
        verdict: 'ALL',
        source: 'ALL',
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
        loadHistoryData();
    });

    function initDOMElements() {
        elements.headerCountBadge = document.getElementById('headerCountBadge');
        elements.headerEventCount = document.getElementById('headerEventCount');
        elements.refreshBtn = document.getElementById('historyRefreshBtn');
        elements.clearBtn = document.getElementById('historyClearBtn');
        elements.searchInput = document.getElementById('historySearchInput');
        elements.searchClear = document.getElementById('historySearchClear');
        elements.sourceFilter = document.getElementById('historySourceFilter');
        elements.riskFilter = document.getElementById('historyRiskFilter');

        // Telemetry Strip
        elements.statTotalEvents = document.getElementById('statTotalEvents');
        elements.statRealEvents = document.getElementById('statRealEvents');
        elements.statSuspiciousEvents = document.getElementById('statSuspiciousEvents');
        elements.statDeepfakeEvents = document.getElementById('statDeepfakeEvents');
        elements.statHighRiskEvents = document.getElementById('statHighRiskEvents');
        elements.telTotalPercent = document.getElementById('telTotalPercent');

        // Workspace
        elements.streamRecordCount = document.getElementById('streamRecordCount');
        elements.loadingState = document.getElementById('historyLoading');
        elements.errorState = document.getElementById('historyError');
        elements.errorMessage = document.getElementById('historyErrorMessage');
        elements.emptyState = document.getElementById('historyEmpty');
        elements.timelineStream = document.getElementById('historyTimelineStream');

        // Pagination
        elements.pagination = document.getElementById('historyPagination');
        elements.paginationInfo = document.getElementById('paginationInfo');
        elements.paginationPrevBtn = document.getElementById('paginationPrevBtn');
        elements.paginationNextBtn = document.getElementById('paginationNextBtn');
        elements.paginationPageIndicator = document.getElementById('paginationPageIndicator');

        // Detail Panel
        elements.detailPanel = document.getElementById('forensicDetailPanel');
        elements.detailEventRef = document.getElementById('detailEventRef');
        elements.detailEmpty = document.getElementById('detailEmptyPlaceholder');
        elements.detailContent = document.getElementById('detailContent');
        elements.detailVerdictBanner = document.getElementById('detailVerdictBanner');
        elements.detailVerdictDot = document.getElementById('detailVerdictDot');
        elements.detailVerdictText = document.getElementById('detailVerdictText');
        elements.detailRiskBadge = document.getElementById('detailRiskBadge');
        elements.detailId = document.getElementById('detailId');
        elements.detailTimestamp = document.getElementById('detailTimestamp');
        elements.detailSource = document.getElementById('detailSource');
        elements.detailPerson = document.getElementById('detailPerson');
        elements.detailConfidence = document.getElementById('detailConfidence');
        elements.detailFakeProb = document.getElementById('detailFakeProb');
        elements.detailRiskScore = document.getElementById('detailRiskScore');
        elements.detailTemporal = document.getElementById('detailTemporal');
        elements.detailFileMode = document.getElementById('detailFileMode');
        elements.detailReasoning = document.getElementById('detailReasoning');
        elements.detailEvidenceStatus = document.getElementById('detailEvidenceStatus');
        elements.detailEvidenceSubtext = document.getElementById('detailEvidenceSubtext');
        elements.detailViewEvidenceBtn = document.getElementById('detailViewEvidenceBtn');

        // Modals
        elements.evidenceModal = document.getElementById('evidenceModal');
        elements.modalEvidenceTitle = document.getElementById('modalEvidenceTitle');
        elements.modalEvidenceImg = document.getElementById('modalEvidenceImg');
        elements.modalEvidenceMeta = document.getElementById('modalEvidenceMeta');
        elements.clearModal = document.getElementById('clearModal');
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
                applyFilters();
            }, 180));
        }

        // Close modals on escape
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                closeEvidenceModal();
                closeClearModal();
            }
        });
    }

    /* ============================================================
       DATA FETCHING & NORMALIZATION
    ============================================================ */

    async function loadHistoryData(forceRefresh = false) {
        if (isLoading) return;
        setLoadingState(true);

        try {
            const response = await fetch(forceRefresh ? '/api/history?refresh=1' : '/api/history', {
                method: 'GET',
                headers: {
                    'Accept': 'application/json'
                }
            });

            if (!response.ok) {
                throw new Error(`API error HTTP ${response.status}: ${response.statusText}`);
            }

            const data = await response.json();
            const rawHistory = Array.isArray(data.history) ? data.history : [];
            const rawStats = data.stats || {};

            allEvents = rawHistory.map(normalizeEventRecord);

            updateTelemetryStrip(rawStats, allEvents);
            applyFilters();

            // Auto-select the first event if none selected
            if (allEvents.length > 0 && !selectedEventId) {
                selectEvent(allEvents[0].id);
            }

            setLoadingState(false);

        } catch (error) {
            console.error('Failed to load forensic detection history:', error);
            showErrorState(error.message || 'Unable to communicate with detection archive.');
        }
    }

    function normalizeEventRecord(item) {
        const id = item.id || 0;
        const type = (item.type || 'webcam').toLowerCase();
        let label = (item.verdict || item.label || 'REAL').toUpperCase();
        if (label === 'FAKE') label = 'DEEPFAKE';

        const fakeProb = Number.isFinite(item.fake_probability)
            ? Number(item.fake_probability)
            : (label === 'DEEPFAKE' ? 0.95 : (label === 'SUSPICIOUS' ? 0.65 : 0.05));

        const confidence = Number.isFinite(item.confidence)
            ? Number(item.confidence)
            : Math.max(fakeProb, 1 - fakeProb);

        let riskLevel = (item.risk_level || '').toUpperCase();
        if (!riskLevel) {
            if (label === 'DEEPFAKE') riskLevel = 'HIGH';
            else if (label === 'SUSPICIOUS') riskLevel = 'MEDIUM';
            else riskLevel = 'LOW';
        }

        const riskScore = Number.isFinite(item.risk_score)
            ? Number(item.risk_score)
            : (riskLevel === 'CRITICAL' ? 0.92 : (riskLevel === 'HIGH' ? 0.85 : (riskLevel === 'MEDIUM' ? 0.55 : 0.12)));

        const temporal = Number.isFinite(item.temporal_consistency)
            ? Number(item.temporal_consistency)
            : null;

        const facesCount = Number.isFinite(item.faces_detected)
            ? item.faces_detected
            : (item.results ? item.results.length : 0);

        // Person / Target identification
        let personId = 'TARGET 01';
        if (item.results && item.results.length > 0) {
            const firstFace = item.results[0];
            personId = `PERSON ${(firstFace.face_index ?? 0) + 1}`;
            if (item.results.length > 1) {
                personId += ` (+${item.results.length - 1} OTHERS)`;
            }
        } else if (facesCount > 1) {
            personId = `${facesCount} PARTICIPANTS`;
        } else if (item.filename) {
            personId = item.filename;
        } else if (type === 'videocall') {
            personId = 'CALL PARTICIPANT';
        }

        return {
            id,
            type,
            label,
            verdict: label,
            fake_probability: fakeProb,
            confidence,
            risk_level: riskLevel,
            risk_score: riskScore,
            temporal_consistency: temporal,
            faces_detected: facesCount,
            filename: item.filename || '',
            verdict_reasoning: item.verdict_reasoning || '',
            analysis_mode: item.analysis_mode || 'standard',
            has_evidence: Boolean(item.has_evidence || (item.evidence_count && item.evidence_count > 0)),
            evidence_count: item.evidence_count || (item.has_evidence ? 1 : 0),
            results: item.results || [],
            timestamp: item.timestamp || '',
            personId
        };
    }

    /* ============================================================
       TELEMETRY STRIP (DERIVED STRICTLY FROM ACTUAL DATA)
    ============================================================ */

    function updateTelemetryStrip(stats, events) {
        const total = typeof stats.total === 'number' ? stats.total : events.length;
        const reals = typeof stats.reals === 'number'
            ? stats.reals
            : events.filter(e => e.label === 'REAL').length;
        const suspicious = typeof stats.suspicious === 'number'
            ? stats.suspicious
            : events.filter(e => e.label === 'SUSPICIOUS').length;
        const fakes = typeof stats.fakes === 'number'
            ? stats.fakes
            : events.filter(e => e.label === 'DEEPFAKE').length;
        const highRisk = typeof stats.high_risk === 'number'
            ? stats.high_risk
            : events.filter(e => e.risk_level === 'HIGH' || e.risk_level === 'CRITICAL').length;

        if (elements.headerEventCount) elements.headerEventCount.textContent = total;
        if (elements.statTotalEvents) elements.statTotalEvents.textContent = total;
        if (elements.statRealEvents) elements.statRealEvents.textContent = reals;
        if (elements.statSuspiciousEvents) elements.statSuspiciousEvents.textContent = suspicious;
        if (elements.statDeepfakeEvents) elements.statDeepfakeEvents.textContent = fakes;
        if (elements.statHighRiskEvents) elements.statHighRiskEvents.textContent = highRisk;

        if (elements.telTotalPercent) {
            elements.telTotalPercent.textContent = total > 0 ? '100%' : '0%';
        }
    }

    /* ============================================================
       FILTERING & SEARCH
    ============================================================ */

    function setVerdictFilter(verdict) {
        currentFilters.verdict = verdict;

        const pills = document.querySelectorAll('.history-filter-group .filter-pill');
        pills.forEach(btn => {
            const v = btn.getAttribute('data-verdict');
            if (v === verdict) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });

        pagination.page = 1;
        applyFilters();
    }

    function onFilterChange() {
        if (elements.sourceFilter) {
            currentFilters.source = elements.sourceFilter.value;
        }
        if (elements.riskFilter) {
            currentFilters.risk = elements.riskFilter.value;
        }
        pagination.page = 1;
        applyFilters();
    }

    function clearSearch() {
        if (elements.searchInput) {
            elements.searchInput.value = '';
            currentFilters.search = '';
        }
        if (elements.searchClear) {
            elements.searchClear.style.display = 'none';
        }
        pagination.page = 1;
        applyFilters();
    }

    function applyFilters() {
        const { verdict, source, risk, search } = currentFilters;
        const searchLower = search.toLowerCase();

        filteredEvents = allEvents.filter(event => {
            // 1. Verdict filter
            if (verdict !== 'ALL') {
                if (verdict === 'DEEPFAKE' && event.label !== 'DEEPFAKE') return false;
                if (verdict === 'SUSPICIOUS' && event.label !== 'SUSPICIOUS') return false;
                if (verdict === 'REAL' && event.label !== 'REAL') return false;
            }

            // 2. Source filter
            if (source !== 'ALL') {
                if (event.type !== source.toLowerCase()) return false;
            }

            // 3. Risk filter
            if (risk !== 'ALL') {
                if (event.risk_level !== risk.toUpperCase()) return false;
            }

            // 4. Search query
            if (searchLower) {
                const searchCorpus = [
                    String(event.id),
                    `DET-${event.id}`,
                    event.type,
                    event.label,
                    event.risk_level,
                    event.personId,
                    event.filename,
                    event.verdict_reasoning,
                    event.analysis_mode
                ].join(' ').toLowerCase();

                if (!searchCorpus.includes(searchLower)) return false;
            }

            return true;
        });

        renderTimelineStream();
    }

    /* ============================================================
       RENDER EVENT TIMELINE STREAM
    ============================================================ */

    function renderTimelineStream() {
        if (!elements.timelineStream) return;

        if (filteredEvents.length === 0) {
            elements.timelineStream.innerHTML = '';
            if (elements.emptyState) elements.emptyState.style.display = 'flex';
            if (elements.pagination) elements.pagination.style.display = 'none';
            if (elements.streamRecordCount) elements.streamRecordCount.textContent = '0 events matching';
            renderDetailPanel(null);
            return;
        }

        if (elements.emptyState) elements.emptyState.style.display = 'none';
        if (elements.errorState) elements.errorState.style.display = 'none';

        // Calculate pagination
        const total = filteredEvents.length;
        pagination.totalPages = Math.max(1, Math.ceil(total / pagination.perPage));
        if (pagination.page > pagination.totalPages) pagination.page = pagination.totalPages;

        const startIndex = (pagination.page - 1) * pagination.perPage;
        const endIndex = Math.min(startIndex + pagination.perPage, total);
        const pageEvents = filteredEvents.slice(startIndex, endIndex);

        if (elements.streamRecordCount) {
            elements.streamRecordCount.textContent = `Displaying ${pageEvents.length} of ${total} events`;
        }

        // Render page cards
        elements.timelineStream.innerHTML = pageEvents.map(event => createEventCardHTML(event)).join('');

        // Update pagination controls
        if (elements.pagination) {
            if (total > pagination.perPage) {
                elements.pagination.style.display = 'flex';
                if (elements.paginationInfo) {
                    elements.paginationInfo.textContent = `Showing ${startIndex + 1}–${endIndex} of ${total} events`;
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

        // Keep selected item active
        if (selectedEventId) {
            const activeCard = document.querySelector(`.timeline-event-card[data-event-id="${selectedEventId}"]`);
            if (activeCard) {
                activeCard.classList.add('selected');
            } else if (pageEvents.length > 0) {
                selectEvent(pageEvents[0].id);
            }
        }
    }

    function createEventCardHTML(event) {
        const isSelected = event.id === selectedEventId;
        const formattedTime = formatTimestamp(event.timestamp);
        const verdictClass = event.label.toLowerCase(); // 'real', 'suspicious', 'deepfake'
        const riskClass = event.risk_level.toLowerCase(); // 'low', 'medium', 'high', 'critical'

        // Verdict Badge
        let verdictBadgeHTML = '';
        if (event.label === 'DEEPFAKE') {
            verdictBadgeHTML = `<span class="verdict-pill deepfake">🔴 DEEPFAKE</span>`;
        } else if (event.label === 'SUSPICIOUS') {
            verdictBadgeHTML = `<span class="verdict-pill suspicious">🟠 SUSPICIOUS</span>`;
        } else {
            verdictBadgeHTML = `<span class="verdict-pill real">🟢 REAL</span>`;
        }

        // Probability
        const fakeProbText = `${(event.fake_probability * 100).toFixed(1)}%`;
        const confidenceText = `${(event.confidence * 100).toFixed(1)}%`;

        // Evidence Button
        const evidenceBtnHTML = event.has_evidence || event.label !== 'REAL'
            ? `<button type="button" class="event-evidence-btn has-evidence" onclick="event.stopPropagation(); openEvidenceModal(${event.id})" title="Inspect forensic evidence frame"><span>🔍</span> EVIDENCE</button>`
            : `<span style="font-size:11px; color:#52525B; font-family:var(--font-mono);">PASSED</span>`;

        return `
            <article
                class="timeline-event-card verdict-${verdictClass} ${isSelected ? 'selected' : ''}"
                data-event-id="${event.id}"
                onclick="selectEvent(${event.id})"
                tabindex="0"
                role="article"
                aria-label="Detection event ${event.id}: ${event.label}, Risk ${event.risk_level}"
            >
                <div class="event-card-top">
                    <div class="event-top-left">
                        <span class="event-time-stamp">${escapeHTML(formattedTime)}</span>
                        <span class="event-source-badge">${escapeHTML(event.type)}</span>
                    </div>
                    <div class="event-top-right">
                        <span class="event-ref-id">#DET-${String(event.id).padStart(4, '0')}</span>
                    </div>
                </div>

                <div class="event-card-body">
                    <!-- WHO -->
                    <div class="event-field-group">
                        <span class="field-sublabel">PERSON / TARGET</span>
                        <span class="field-val-person" title="${escapeHTML(event.personId)}">${escapeHTML(event.personId)}</span>
                    </div>

                    <!-- WHAT (VERDICT) -->
                    <div class="event-field-group">
                        <span class="field-sublabel">VERDICT</span>
                        ${verdictBadgeHTML}
                    </div>

                    <!-- RISK -->
                    <div class="event-field-group">
                        <span class="field-sublabel">RISK LEVEL</span>
                        <span class="risk-badge ${riskClass}">${escapeHTML(event.risk_level)}</span>
                    </div>

                    <!-- CERTAINTY -->
                    <div class="event-field-group">
                        <span class="field-sublabel">FAKE PROB</span>
                        <span class="event-stat-val ${event.fake_probability >= 0.5 ? 'high' : ''}">${fakeProbText}</span>
                    </div>

                    <!-- EVIDENCE / ACTION -->
                    <div class="event-action-group">
                        ${evidenceBtnHTML}
                    </div>
                </div>
            </article>
        `;
    }

    function changePage(delta) {
        const targetPage = pagination.page + delta;
        if (targetPage >= 1 && targetPage <= pagination.totalPages) {
            pagination.page = targetPage;
            renderTimelineStream();
            // Scroll to top of timeline
            if (elements.timelineStream) {
                elements.timelineStream.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }
        }
    }

    /* ============================================================
       FORENSIC INVESTIGATION DETAIL PANEL
    ============================================================ */

    function selectEvent(eventId) {
        selectedEventId = eventId;

        // Update card highlight
        document.querySelectorAll('.timeline-event-card').forEach(card => {
            if (card.getAttribute('data-event-id') === String(eventId)) {
                card.classList.add('selected');
            } else {
                card.classList.remove('selected');
            }
        });

        const event = allEvents.find(e => e.id === eventId);
        renderDetailPanel(event);
    }

    function renderDetailPanel(event) {
        if (!event) {
            if (elements.detailEmpty) elements.detailEmpty.style.display = 'flex';
            if (elements.detailContent) elements.detailContent.style.display = 'none';
            if (elements.detailEventRef) elements.detailEventRef.textContent = '#SELECT-EVENT';
            return;
        }

        if (elements.detailEmpty) elements.detailEmpty.style.display = 'none';
        if (elements.detailContent) elements.detailContent.style.display = 'flex';
        if (elements.detailEventRef) elements.detailEventRef.textContent = `#DET-${String(event.id).padStart(4, '0')}`;

        // Verdict Banner
        if (elements.detailVerdictBanner) {
            elements.detailVerdictBanner.className = `detail-verdict-banner ${event.label.toLowerCase()}`;
        }
        if (elements.detailVerdictText) {
            elements.detailVerdictText.textContent = event.label;
            elements.detailVerdictText.style.color = event.label === 'DEEPFAKE'
                ? '#EF4444'
                : (event.label === 'SUSPICIOUS' ? '#F59E0B' : '#10B981');
        }
        if (elements.detailRiskBadge) {
            elements.detailRiskBadge.textContent = `RISK: ${event.risk_level}`;
            elements.detailRiskBadge.style.color = (event.risk_level === 'HIGH' || event.risk_level === 'CRITICAL')
                ? '#EF4444'
                : (event.risk_level === 'MEDIUM' ? '#F59E0B' : '#10B981');
        }

        // Meta Grid
        if (elements.detailId) elements.detailId.textContent = `#DET-${String(event.id).padStart(4, '0')}`;
        if (elements.detailTimestamp) elements.detailTimestamp.textContent = formatTimestamp(event.timestamp);
        if (elements.detailSource) elements.detailSource.textContent = event.type.toUpperCase();
        if (elements.detailPerson) elements.detailPerson.textContent = event.personId;
        if (elements.detailConfidence) elements.detailConfidence.textContent = `${(event.confidence * 100).toFixed(1)}%`;
        if (elements.detailFakeProb) elements.detailFakeProb.textContent = `${(event.fake_probability * 100).toFixed(1)}%`;
        if (elements.detailRiskScore) elements.detailRiskScore.textContent = `${(event.risk_score * 100).toFixed(0)}%`;

        if (elements.detailTemporal) {
            elements.detailTemporal.textContent = event.temporal_consistency !== null
                ? `${(event.temporal_consistency * 100).toFixed(0)}%`
                : 'Nominal (Single Frame)';
        }

        if (elements.detailFileMode) {
            const mode = event.analysis_mode.toUpperCase();
            const filename = event.filename ? ` // ${event.filename}` : '';
            elements.detailFileMode.textContent = `MODE: ${mode}${filename}`;
        }

        // Reasoning
        if (elements.detailReasoning) {
            let reasoning = event.verdict_reasoning;
            if (!reasoning) {
                if (event.label === 'DEEPFAKE') {
                    reasoning = `High-confidence synthetic facial anomaly confirmed with ${(event.fake_probability * 100).toFixed(1)}% certainty. Risk classification elevated to ${event.risk_level}.`;
                } else if (event.label === 'SUSPICIOUS') {
                    reasoning = `Temporal variance or synthetic boundary artifact detected above threshold. Flagged for review.`;
                } else {
                    reasoning = `Facial structures and temporal consistency verify genuine biometric patterns. Nominal variance recorded.`;
                }
            }
            elements.detailReasoning.textContent = reasoning;
        }

        // Evidence Vault Connection
        const frameCount = event.evidence_count || (event.has_evidence ? 1 : 0);
        if (elements.detailEvidenceStatus) {
            elements.detailEvidenceStatus.textContent = `${frameCount} FRAME${frameCount === 1 ? '' : 'S'}`;
        }

        if (elements.detailEvidenceSubtext) {
            if (event.has_evidence || frameCount > 0) {
                elements.detailEvidenceSubtext.textContent = `Annotated forensic frames are archived in the encrypted vault for detection #${event.id}.`;
            } else {
                elements.detailEvidenceSubtext.textContent = `No visual frame captures were triggered for this nominal detection.`;
            }
        }

        if (elements.detailViewEvidenceBtn) {
            if (event.has_evidence || event.label !== 'REAL') {
                elements.detailViewEvidenceBtn.style.display = 'inline-flex';
                elements.detailViewEvidenceBtn.setAttribute('data-target-id', event.id);
            } else {
                elements.detailViewEvidenceBtn.style.display = 'none';
            }
        }
    }

    function triggerDetailEvidenceView() {
        if (!elements.detailViewEvidenceBtn) return;
        const targetId = elements.detailViewEvidenceBtn.getAttribute('data-target-id');
        if (targetId) {
            openEvidenceModal(Number(targetId));
        }
    }

    /* ============================================================
       STEP 10 FORENSIC EVIDENCE MODAL (REUSED)
    ============================================================ */

    async function openEvidenceModal(detectionId) {
        if (!elements.evidenceModal) return;

        const event = allEvents.find(e => e.id === Number(detectionId));
        const idRef = `#DET-${String(detectionId).padStart(4, '0')}`;

        if (elements.modalEvidenceTitle) {
            elements.modalEvidenceTitle.textContent = `FORENSIC EVIDENCE // ${idRef}`;
        }

        if (elements.modalEvidenceImg) {
            // Set fallback placeholder initially
            elements.modalEvidenceImg.src = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='600' height='340' viewBox='0 0 600 340'%3E%3Crect width='600' height='340' fill='%23070707'/%3E%3Ctext x='50%25' y='50%25' dominant-baseline='middle' text-anchor='middle' fill='%238E8E93' font-family='monospace' font-size='13'%3ERetrieving Vault Evidence Frame...%3C/text%3E%3C/svg%3E";
        }

        // Render metadata immediately from event record
        if (elements.modalEvidenceMeta && event) {
            elements.modalEvidenceMeta.innerHTML = `
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">INCIDENT REF</div>
                    <div class="dash-modal-meta-value">${idRef}</div>
                </div>
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">VERDICT</div>
                    <div class="dash-modal-meta-value" style="color:${event.label === 'DEEPFAKE' ? '#EF4444' : (event.label === 'SUSPICIOUS' ? '#F59E0B' : '#10B981')}">${event.label}</div>
                </div>
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">RISK LEVEL</div>
                    <div class="dash-modal-meta-value" style="color:${(event.risk_level === 'HIGH' || event.risk_level === 'CRITICAL') ? '#EF4444' : '#E5E5E5'}">${event.risk_level}</div>
                </div>
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">FAKE PROBABILITY</div>
                    <div class="dash-modal-meta-value">${(event.fake_probability * 100).toFixed(1)}%</div>
                </div>
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">SOURCE CHANNEL</div>
                    <div class="dash-modal-meta-value">${event.type.toUpperCase()}</div>
                </div>
                <div class="dash-modal-meta-item">
                    <div class="dash-modal-meta-label">TARGET</div>
                    <div class="dash-modal-meta-value">${escapeHTML(event.personId)}</div>
                </div>
            `;
        }

        elements.evidenceModal.style.display = 'flex';

        // Query /api/evidence/<id> for actual annotated frame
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

            // Fallback to direct evidence image endpoint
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
       CLEAR HISTORY PURGE
    ============================================================ */

    function openClearConfirmModal() {
        if (elements.clearModal) {
            elements.clearModal.style.display = 'flex';
        }
    }

    function closeClearModal() {
        if (elements.clearModal) {
            elements.clearModal.style.display = 'none';
        }
    }

    async function executeClearHistory() {
        closeClearModal();
        setLoadingState(true);

        try {
            const resp = await fetch('/api/history/clear', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                }
            });

            if (!resp.ok) {
                throw new Error('Failed to purge history logs.');
            }

            // Reload fresh history
            await loadHistoryData();

        } catch (error) {
            console.error('Clear history error:', error);
            showErrorState(error.message || 'Error occurred while purging history logs.');
        } finally {
            setLoadingState(false);
        }
    }

    /* ============================================================
       UI STATE HELPERS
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
                : `<span class="btn-icon">🔄</span> Refresh Stream`;
        }
    }

    function showErrorState(message) {
        setLoadingState(false);
        if (elements.errorState) elements.errorState.style.display = 'flex';
        if (elements.errorMessage) elements.errorMessage.textContent = message;
        if (elements.timelineStream) elements.timelineStream.innerHTML = '';
        if (elements.emptyState) elements.emptyState.style.display = 'none';
        if (elements.pagination) elements.pagination.style.display = 'none';
        renderDetailPanel(null);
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

    // Expose global methods for inline HTML onclick handlers
    window.loadHistoryData = loadHistoryData;
    window.setVerdictFilter = setVerdictFilter;
    window.onFilterChange = onFilterChange;
    window.clearSearch = clearSearch;
    window.selectEvent = selectEvent;
    window.changePage = changePage;
    window.openEvidenceModal = openEvidenceModal;
    window.closeEvidenceModal = closeEvidenceModal;
    window.triggerDetailEvidenceView = triggerDetailEvidenceView;
    window.openClearConfirmModal = openClearConfirmModal;
    window.closeClearModal = closeClearModal;
    window.executeClearHistory = executeClearHistory;

})();
