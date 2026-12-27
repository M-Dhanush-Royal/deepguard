/**
 * DeepGuard — Main Application Script (Upgraded)
 * Global utilities, navbar, toast notifications, page transitions, and error handling.
 */

// ── Navbar scroll effect ──────────────────────────
const navbar = document.getElementById('navbar');
if (navbar) {
    window.addEventListener('scroll', () => {
        navbar.classList.toggle('scrolled', window.scrollY > 10);
    });
}

// ── Collapsible Sidebar & Mobile Drawer ───────────
const navToggle = document.getElementById('navToggle');
const sidebarBackdrop = document.getElementById('sidebarBackdrop');
const SIDEBAR_STORAGE_KEY = 'deepguard_sidebar_collapsed';

function syncSidebarState() {
    if (!document.body.classList.contains('dg-has-sidebar')) return;
    if (window.innerWidth > 960) {
        document.body.classList.remove('sidebar-mobile-open');
        try {
            const collapsed = localStorage.getItem(SIDEBAR_STORAGE_KEY) === '1';
            document.body.classList.toggle('sidebar-collapsed', collapsed);
            document.documentElement.classList.toggle('sidebar-collapsed-init', collapsed);
        } catch (e) { }
    } else {
        document.body.classList.remove('sidebar-collapsed');
        document.documentElement.classList.remove('sidebar-collapsed-init');
    }
}

syncSidebarState();
window.addEventListener('resize', syncSidebarState);

if (navToggle) {
    navToggle.addEventListener('click', () => {
        if (!document.body.classList.contains('dg-has-sidebar')) return;
        if (window.innerWidth <= 960) {
            document.body.classList.toggle('sidebar-mobile-open');
        } else {
            const next = !document.body.classList.contains('sidebar-collapsed');
            document.body.classList.toggle('sidebar-collapsed', next);
            document.documentElement.classList.toggle('sidebar-collapsed-init', next);
            try {
                localStorage.setItem(SIDEBAR_STORAGE_KEY, next ? '1' : '0');
            } catch (e) { }
        }
    });
}

if (sidebarBackdrop) {
    sidebarBackdrop.addEventListener('click', () => {
        document.body.classList.remove('sidebar-mobile-open');
    });
}

// ── Page Transition Loading Overlay ───────────────
const dgPageLoader = document.getElementById('dgPageLoader');

function hidePageLoader() {
    if (dgPageLoader) dgPageLoader.classList.remove('active');
}

window.addEventListener('pageshow', hidePageLoader);
document.addEventListener('DOMContentLoaded', hidePageLoader);

document.addEventListener('click', (event) => {
    if (!dgPageLoader || event.defaultPrevented) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;

    const anchor = event.target.closest('a[href]');
    if (!anchor) return;
    if (anchor.target === '_blank' || anchor.hasAttribute('download')) return;

    const href = anchor.getAttribute('href') || '';
    if (!href || href.startsWith('#') || href.startsWith('javascript:') || href.startsWith('mailto:')) return;
    if (href.includes('/export') || href.includes('/auth/google')) return;

    try {
        const targetUrl = new URL(anchor.href, window.location.origin);
        if (targetUrl.origin !== window.location.origin) return;
        if (targetUrl.pathname === window.location.pathname && targetUrl.search === window.location.search) {
            document.body.classList.remove('sidebar-mobile-open');
            return;
        }
        document.body.classList.remove('sidebar-mobile-open');
        dgPageLoader.classList.add('active');
    } catch (e) { }
});

// ══════════════════════════════════════════════════
// ══════════════════════════════════════════════════
//  Cybersecurity Toast & Alert Notification System
// ══════════════════════════════════════════════════

let toastQueue = [];
let toastActive = false;

/**
 * Show a toast notification with cybersecurity HUD styling.
 * @param {string} message - The message text
 * @param {'success'|'danger'|'warning'|'info'} type - Toast type
 * @param {number} duration - Auto-dismiss in ms (default 4000)
 */
function showToast(message, type = 'info', duration = 4000) {
    // Remove existing
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;

    const titles = {
        danger: 'THREAT DETECTED',
        warning: 'SUSPICIOUS ANOMALY',
        success: 'AUTHENTICATED',
        info: 'SYSTEM NOTICE'
    };

    const icons = {
        danger: '🚨',
        warning: '⚡',
        success: '✓',
        info: 'ℹ'
    };

    const cleanType = titles[type] ? type : 'info';
    const titleText = titles[cleanType];
    const iconText = icons[cleanType];

    toast.innerHTML = `
        <div class="toast-header">
            <span class="toast-chip toast-chip-${cleanType}">
                <span class="toast-chip-icon">${iconText}</span>
                <span>${titleText}</span>
            </span>
            <button class="toast-close-btn" onclick="this.closest('.toast').remove()" title="Dismiss">✕</button>
        </div>
        <div class="toast-body">
            <span class="toast-message">${message}</span>
        </div>
    `;

    document.body.appendChild(toast);

    setTimeout(() => {
        toast.style.animation = 'slideOutRight 0.25s ease-in forwards';
        setTimeout(() => toast.remove(), 250);
    }, duration);
}

/**
 * Show a structured cybersecurity incident alert notification.
 * @param {Object} data - { verdict, risk_level, risk_score, username, person, timestamp, message }
 * @param {number} duration - Auto-dismiss in ms (default 5000)
 */
function showSecurityAlert(data, duration = 5000) {
    if (!data || typeof data !== 'object') {
        return;
    }

    const rawVerdict = String(data.verdict || 'UNKNOWN').toUpperCase();
    const verdict = ['REAL', 'SUSPICIOUS', 'DEEPFAKE'].includes(rawVerdict) ? rawVerdict : 'UNKNOWN';
    const rawRisk = String(data.risk_level || 'LOW').toUpperCase();
    const riskLevel = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'].includes(rawRisk) ? rawRisk : 'LOW';

    const isThreat = verdict === 'DEEPFAKE' || riskLevel === 'HIGH' || riskLevel === 'CRITICAL';
    const isSuspicious = verdict === 'SUSPICIOUS' || riskLevel === 'MEDIUM';
    const alertType = isThreat ? 'danger' : (isSuspicious ? 'warning' : 'success');

    const person = data.person || data.username || data.target_username || '';
    const score = Number.isFinite(Number(data.risk_score)) ? Math.round(Number(data.risk_score) * 100) : null;
    const timestamp = data.timestamp ? (data.timestamp.includes('T') ? data.timestamp.split('T')[1].substring(0, 8) : data.timestamp) : new Date().toLocaleTimeString();

    // Check if on a page with an evidence container
    const evidenceEl = document.getElementById('webcamEvidenceCard') || document.getElementById('evidenceViewerSection');

    // Remove existing
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const toast = document.createElement('div');
    toast.className = `toast ${alertType} toast-security-alert`;

    const titleText = isThreat ? 'SECURITY INCIDENT ALERT' : (isSuspicious ? 'SUSPICIOUS ACTIVITY' : 'SECURITY NOMINAL');
    const iconText = isThreat ? '🚨' : (isSuspicious ? '⚠️' : '✓');

    toast.innerHTML = `
        <div class="toast-header">
            <span class="toast-chip toast-chip-${alertType}">
                <span class="toast-chip-icon">${iconText}</span>
                <span>${titleText}</span>
            </span>
            <span class="toast-time">${timestamp}</span>
            <button class="toast-close-btn" onclick="this.closest('.toast').remove()" title="Dismiss">✕</button>
        </div>
        <div class="toast-body">
            <div class="toast-telemetry-row">
                <span class="toast-metric"><strong>VERDICT:</strong> ${verdict}</span>
                <span class="toast-metric"><strong>RISK:</strong> ${riskLevel}</span>
                ${score !== null ? `<span class="toast-metric"><strong>SCORE:</strong> ${score}%</span>` : ''}
            </div>
            ${person ? `<div class="toast-target"><strong>SOURCE:</strong> ${person}</div>` : ''}
            ${data.message ? `<div class="toast-subtext">${data.message}</div>` : ''}
        </div>
        ${evidenceEl ? `
        <div class="toast-footer">
            <button class="toast-evidence-btn" onclick="document.querySelector('#webcamEvidenceCard, #evidenceViewerSection')?.scrollIntoView({behavior:'smooth', block:'start'}); this.closest('.toast').remove();">
                <span>VIEW EVIDENCE ↓</span>
            </button>
        </div>
        ` : ''}
    `;

    document.body.appendChild(toast);

    setTimeout(() => {
        toast.style.animation = 'slideOutRight 0.25s ease-in forwards';
        setTimeout(() => toast.remove(), 250);
    }, duration);
}

// Backward compat — showAlert calls showToast
function showAlert(message, type = 'danger', duration = 4000) {
    showToast(message, type, duration);
}

window.showToast = showToast;
window.showAlert = showAlert;
window.showSecurityAlert = showSecurityAlert;

// ── Alert Overlay System (kept for legacy pages) ──
const alertOverlay = document.getElementById('alertOverlay');
let alertTimeout = null;

function showAlertOverlay(message, type = 'danger', duration = 3000) {
    if (!alertOverlay) return;

    clearTimeout(alertTimeout);
    alertOverlay.textContent = '';

    const icon = type === 'danger' ? '⚠️' : '✅';
    alertOverlay.innerHTML = `${icon} ${message}`;
    alertOverlay.className = `alert-overlay alert-${type} active`;

    alertTimeout = setTimeout(() => {
        alertOverlay.classList.remove('active');
    }, duration);
}

// ── API Helper (with JWT + error handling) ────────
const API_BASE = '';  // Same origin

async function apiGet(endpoint) {
    try {
        const headers = {};

        const res = await fetch(`${API_BASE}${endpoint}`, { headers });

        if (res.status === 429) {
            showToast('Too many requests. Please slow down.', 'danger');
            throw new Error('Rate limited');
        }
        if (res.status === 401) {
            showToast('Session expired. Please log in again.', 'danger');
            setTimeout(() => window.location.href = '/login', 1500);
            throw new Error('Unauthorized');
        }
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return await res.json();
    } catch (err) {
        console.error(`API GET ${endpoint} failed:`, err);
        throw err;
    }
}

async function apiPost(endpoint, body, isFormData = false) {
    try {
        const options = { method: 'POST' };

        if (isFormData) {
            options.body = body;
        } else {
            options.headers = { 'Content-Type': 'application/json' };
            options.body = JSON.stringify(body);
        }

        const res = await fetch(`${API_BASE}${endpoint}`, options);

        if (res.status === 429) {
            const data = await res.json().catch(() => ({}));
            showToast(data.error || 'Too many requests. Please slow down.', 'danger');
            throw new Error('Rate limited');
        }
        if (res.status === 401) {
            showToast('Session expired. Please log in again.', 'danger');
            throw new Error('Unauthorized');
        }
        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error(data.error || `HTTP ${res.status}`);
        }
        return await res.json();
    } catch (err) {
        console.error(`API POST ${endpoint} failed:`, err);
        throw err;
    }
}

// ── Utility Functions ─────────────────────────────
function formatPercent(value) {
    return `${(value * 100).toFixed(1)}%`;
}

function getStatusClass(label) {
    switch (label) {
        case 'DEEPFAKE':
        case 'FAKE': return 'fake';
        case 'REAL': return 'real';
        case 'SUSPICIOUS': return 'suspicious';
        default: return '';
    }
}

function getLabel(label) {
    const icons = {
        'DEEPFAKE': '⚠️ DEEPFAKE',
        'FAKE': '⚠️ DEEPFAKE',
        'REAL': '✅ REAL',
        'SUSPICIOUS': '⚡ SUSPICIOUS',
        'NO_FACE': '👤 No Face'
    };
    return icons[label] || label;
}

// ── Page Load Animation ───────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    // Page entrance animation
    document.body.classList.add('page-loaded');

    // Animate cards on scroll
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.style.animation = 'fadeInUp 0.6s ease-out forwards';
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.1 });

    document.querySelectorAll('.glass-card').forEach(card => {
        card.style.opacity = '0';
        card.style.transform = 'translateY(20px)';
        observer.observe(card);
    });

    // Pre-warm ML detector asynchronously only on detection workspaces
    if (['/webcam', '/upload', '/videocall'].includes(window.location.pathname)) {
        apiGet('/api/health?warmup=1').catch(() => {
            console.warn('⚠️  Could not reach DeepGuard server');
        });
    }
});
