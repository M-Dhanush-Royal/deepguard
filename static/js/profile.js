/**
 * DeepGuard — Profile & Security Settings Controller
 * Step 15 — Identity, Account Protection, and Security Preferences
 * Strictly synchronizes with DeepGuardBuzzer and localStorage alarm state.
 */

(function () {
    'use strict';

    // DOM Elements
    const elements = {};

    document.addEventListener('DOMContentLoaded', () => {
        initDOMElements();
        bindEventListeners();
        loadUserProfile();
        updateProfileAlarmDisplay();
    });

    // Re-sync on browser back/forward or tab visibility change
    window.addEventListener('pageshow', () => {
        updateProfileAlarmDisplay();
    });

    window.addEventListener('storage', (e) => {
        if (e.key === 'deepguard_alarm_muted') {
            updateProfileAlarmDisplay();
        }
    });

    function initDOMElements() {
        // Identity
        elements.profileAvatar = document.getElementById('profileAvatar');
        elements.profileUsername = document.getElementById('profileUsername');
        elements.profileEmail = document.getElementById('profileEmail');
        elements.profileJoined = document.getElementById('profileJoined');
        elements.profileLastLogin = document.getElementById('profileLastLogin');
        elements.profileAccountStatus = document.getElementById('profileAccountStatus');

        // Alarm Controls
        elements.alarmBanner = document.getElementById('alarmHeroBanner');
        elements.alarmStateTitle = document.getElementById('alarmStateTitle');
        elements.alarmStateSubtext = document.getElementById('alarmStateSubtext');
        elements.alarmToggleBtn = document.getElementById('profileAlarmToggleBtn');
        elements.statusAudibleBadge = document.getElementById('statusAudibleBadge');

        // Password Form
        elements.passwordForm = document.getElementById('changePasswordForm');
        elements.passwordAlert = document.getElementById('passwordAlert');
        elements.currentPassword = document.getElementById('currentPassword');
        elements.newPassword = document.getElementById('newPassword');
        elements.confirmPassword = document.getElementById('confirmNewPassword');
        elements.passwordSubmitBtn = document.getElementById('passwordSubmitBtn');
    }

    function bindEventListeners() {
        if (elements.passwordForm) {
            elements.passwordForm.addEventListener('submit', handlePasswordChange);
        }
    }

    /* ============================================================
       1. USER PROFILE HYDRATION
    ============================================================ */

    async function loadUserProfile() {
        try {
            const resp = await fetch('/auth/me', {
                method: 'GET',
                headers: { 'Accept': 'application/json' }
            });

            if (!resp.ok) {
                if (resp.status === 401) {
                    window.location.href = '/login';
                    return;
                }
                throw new Error(`HTTP ${resp.status}`);
            }

            const data = await resp.json();
            const user = data.user;
            if (!user) return;

            // Render actual user data
            if (elements.profileUsername) elements.profileUsername.textContent = user.username;
            if (elements.profileEmail) elements.profileEmail.textContent = user.email;

            if (elements.profileAvatar) {
                const initial = (user.username || 'U').charAt(0).toUpperCase();
                elements.profileAvatar.textContent = initial;
            }

            if (elements.profileJoined) {
                elements.profileJoined.textContent = user.created_at
                    ? formatTimestamp(user.created_at)
                    : 'System Record';
            }

            if (elements.profileLastLogin) {
                elements.profileLastLogin.textContent = user.last_login
                    ? formatTimestamp(user.last_login)
                    : 'Active Current Session';
            }

            if (elements.profileAccountStatus) {
                elements.profileAccountStatus.textContent = 'ACTIVE / AUTHENTICATED';
            }

        } catch (err) {
            console.warn('[DeepGuard Profile] Profile telemetry fetch error:', err);
        }
    }

    /* ============================================================
       2. ALARM & BUZZER SYNCHRONIZATION
    ============================================================ */

    function isAlarmMuted() {
        if (window.DeepGuardBuzzer && typeof window.DeepGuardBuzzer.isMuted === 'function') {
            return window.DeepGuardBuzzer.isMuted();
        }
        try {
            return localStorage.getItem('deepguard_alarm_muted') === 'true';
        } catch (_) {
            return false;
        }
    }

    function updateProfileAlarmDisplay() {
        const muted = isAlarmMuted();

        if (elements.alarmBanner) {
            elements.alarmBanner.className = `alarm-hero-banner ${muted ? 'alarm-muted' : 'alarm-on'}`;
        }

        if (elements.alarmStateTitle) {
            elements.alarmStateTitle.innerHTML = muted
                ? `<span class="alarm-state-dot"></span><span>ALARM MUTED</span>`
                : `<span class="alarm-state-dot"></span><span>ALARM ON</span>`;
        }

        if (elements.alarmStateSubtext) {
            elements.alarmStateSubtext.textContent = muted
                ? 'Audible buzzer muted. AI surveillance and visual threat detection remain 100% active.'
                : 'Audible alarms enabled. Real-time synthesized threat response armed for high-risk detections.';
        }

        if (elements.alarmToggleBtn) {
            if (muted) {
                elements.alarmToggleBtn.className = 'alarm-toggle-control-btn btn-unmute';
                elements.alarmToggleBtn.innerHTML = `<span>🔔</span> ENABLE ALARM`;
                elements.alarmToggleBtn.title = 'ARM AUDIBLE ALARM · Real-time audible threat response armed';
            } else {
                elements.alarmToggleBtn.className = 'alarm-toggle-control-btn btn-mute';
                elements.alarmToggleBtn.innerHTML = `<span>🔕</span> MUTE ALARM`;
                elements.alarmToggleBtn.title = 'MUTE AUDIBLE ALARM · AI surveillance remains active';
            }
        }

        // Protection Status Row
        if (elements.statusAudibleBadge) {
            if (muted) {
                elements.statusAudibleBadge.className = 'status-indicator-badge muted';
                elements.statusAudibleBadge.innerHTML = `<span class="status-dot"></span><span>MUTED</span>`;
            } else {
                elements.statusAudibleBadge.className = 'status-indicator-badge active';
                elements.statusAudibleBadge.innerHTML = `<span class="status-dot"></span><span>ALARM ON</span>`;
            }
        }
    }

    function toggleProfileAlarm() {
        if (window.DeepGuardBuzzer && typeof window.DeepGuardBuzzer.toggleMute === 'function') {
            window.DeepGuardBuzzer.toggleMute();
        } else {
            const current = isAlarmMuted();
            try {
                localStorage.setItem('deepguard_alarm_muted', current ? 'false' : 'true');
            } catch (_) {}
        }

        // Update profile display immediately
        updateProfileAlarmDisplay();

        // Also ensure navbar button updates
        if (window.DeepGuardBuzzer && typeof window.DeepGuardBuzzer.updateAllToggleButtons === 'function') {
            window.DeepGuardBuzzer.updateAllToggleButtons();
        }
    }

    /* ============================================================
       3. TEST AUDIO TONES
    ============================================================ */

    function testWarningTone() {
        if (window.DeepGuardBuzzer && typeof window.DeepGuardBuzzer.playWarning === 'function') {
            window.DeepGuardBuzzer.playWarning(true);
        }
    }

    function testAlarmTone() {
        if (window.DeepGuardBuzzer && typeof window.DeepGuardBuzzer.playAlarm === 'function') {
            window.DeepGuardBuzzer.playAlarm(true);
        }
    }

    /* ============================================================
       4. ACCOUNT SECURITY (CHANGE PASSWORD)
    ============================================================ */

    async function handlePasswordChange(e) {
        e.preventDefault();
        hidePasswordAlert();

        const currentPw = elements.currentPassword ? elements.currentPassword.value : '';
        const newPw = elements.newPassword ? elements.newPassword.value : '';
        const confirmPw = elements.confirmPassword ? elements.confirmPassword.value : '';

        if (!currentPw || !newPw) {
            showPasswordAlert('Both current and new password are required.', 'error');
            return;
        }

        if (newPw !== confirmPw) {
            showPasswordAlert('New passwords do not match.', 'error');
            return;
        }

        if (newPw.length < 6) {
            showPasswordAlert('New password must be at least 6 characters long.', 'error');
            return;
        }

        setPasswordSubmitLoading(true);

        try {
            const resp = await fetch('/auth/change-password', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Accept': 'application/json'
                },
                body: JSON.stringify({
                    current_password: currentPw,
                    new_password: newPw
                })
            });

            const data = await resp.json();

            if (!resp.ok) {
                throw new Error(data.error || 'Failed to update password.');
            }

            showPasswordAlert('CREDENTIALS UPDATED · Password changed successfully.', 'success');
            if (elements.passwordForm) elements.passwordForm.reset();

        } catch (err) {
            showPasswordAlert(err.message || 'Update failed — please try again.', 'error');
        } finally {
            setPasswordSubmitLoading(false);
        }
    }

    function showPasswordAlert(msg, type) {
        if (!elements.passwordAlert) return;
        elements.passwordAlert.className = `form-alert ${type}`;
        elements.passwordAlert.textContent = msg;
        elements.passwordAlert.style.display = 'block';
    }

    function hidePasswordAlert() {
        if (!elements.passwordAlert) return;
        elements.passwordAlert.style.display = 'none';
    }

    function setPasswordSubmitLoading(loading) {
        if (!elements.passwordSubmitBtn) return;
        elements.passwordSubmitBtn.disabled = loading;
        elements.passwordSubmitBtn.innerHTML = loading
            ? `<span>⏳</span> Updating Credentials...`
            : `<span>🔐</span> Update Password`;
    }

    /* ============================================================
       5. SIGN OUT
    ============================================================ */

    async function executeSignOut() {
        try {
            await fetch('/auth/logout', {
                method: 'POST',
                headers: { 'Accept': 'application/json' }
            });
        } catch (_) {
            // Best effort network request
        } finally {
            try {
                localStorage.removeItem('deepguard_user');
            } catch (_) {}
            window.location.href = '/login';
        }
    }

    /* ============================================================
       HELPERS
    ============================================================ */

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

            return `${yyyy}-${mm}-${dd} ${hh}:${min}`;
        } catch {
            return isoStr;
        }
    }

    // Window exports for HTML onclick handlers
    window.toggleProfileAlarm = toggleProfileAlarm;
    window.testWarningTone = testWarningTone;
    window.testAlarmTone = testAlarmTone;
    window.executeSignOut = executeSignOut;
    window.loadUserProfile = loadUserProfile;

})();
