/**
 * DeepGuard — Audible Security Buzzer & Alarm System
 *
 * Uses the Web Audio API to synthesize responsive, low-latency
 * security alert sounds without external audio dependencies:
 *  - REAL: No alarm
 *  - SUSPICIOUS / MEDIUM RISK: Short warning chime
 *  - DEEPFAKE / HIGH / CRITICAL RISK: Urgent security alarm buzzer
 *
 * Handles:
 *  - Browser autoplay policy unlocking via user gestures
 *  - Cooldown & deduplication to prevent audio loop fatigue
 *  - Local storage mute/unmute persistence
 *  - Visual alarm pulse indicators
 *  - Graceful fallback if Web Audio is unsupported or restricted
 */

(function () {
    "use strict";

    // ============================================================
    // STATE & CONFIGURATION
    // ============================================================

    let audioCtx = null;
    let isAudioUnlocked = false;
    let activeOscillators = [];

    let lastAlarmTime = 0;
    let lastWarningTime = 0;
    let lastTriggeredSeverity = null; // 'warning' | 'alarm'

    const ALARM_COOLDOWN_MS = 5000;    // 5s cooldown between deepfake alarms
    const WARNING_COOLDOWN_MS = 4000;  // 4s cooldown between suspicious warnings

    const STORAGE_KEY_MUTED = "deepguard_alarm_muted";

    // ============================================================
    // AUDIO CONTEXT & AUTOPLAY UNLOCK
    // ============================================================

    function getAudioContext() {
        if (!audioCtx) {
            const AudioContextClass = window.AudioContext || window.webkitAudioContext;
            if (AudioContextClass) {
                try {
                    audioCtx = new AudioContextClass();
                } catch (err) {
                    console.debug("[DeepGuard Buzzer] AudioContext creation failed:", err);
                }
            }
        }
        return audioCtx;
    }

    async function unlockAudio() {
        const ctx = getAudioContext();
        if (!ctx) return;

        if (ctx.state === "suspended") {
            try {
                await ctx.resume();
                isAudioUnlocked = true;
                console.debug("[DeepGuard Buzzer] AudioContext resumed successfully.");
            } catch (err) {
                console.debug("[DeepGuard Buzzer] AudioContext resume failed:", err);
            }
        } else if (ctx.state === "running") {
            isAudioUnlocked = true;
        }
    }

    // Auto-unlock on first user interaction anywhere on the page
    function setupUserGestureUnlock() {
        const unlockEvents = ["click", "keydown", "touchstart"];
        const onFirstInteraction = () => {
            unlockAudio();
            unlockEvents.forEach((evt) => {
                document.removeEventListener(evt, onFirstInteraction, { capture: true });
            });
        };

        unlockEvents.forEach((evt) => {
            document.addEventListener(evt, onFirstInteraction, { capture: true, passive: true });
        });
    }

    // ============================================================
    // MUTE STATE MANAGEMENT
    // ============================================================

    function isMuted() {
        try {
            return localStorage.getItem(STORAGE_KEY_MUTED) === "true";
        } catch (_) {
            return false;
        }
    }

    function setMuted(muted) {
        try {
            localStorage.setItem(STORAGE_KEY_MUTED, muted ? "true" : "false");
        } catch (_) {}
        updateAllToggleButtons();
    }

    function toggleMute() {
        const newState = !isMuted();
        setMuted(newState);
        return newState;
    }

    function updateAllToggleButtons() {
        const muted = isMuted();

        // 1. Generic & Navbar / Webcam toggle buttons
        const allToggleBtns = document.querySelectorAll("#alarmToggleBtn, .nav-alarm-toggle, .webcam-alarm-toggle");

        if (muted) {
            allToggleBtns.forEach((btn) => {
                const labelEl = btn.querySelector(".alarm-label") || btn.querySelector("span:not(.alarm-dot):not(.alarm-icon)");
                const iconEl = btn.querySelector(".alarm-icon");

                btn.classList.add("btn-muted", "alarm-muted");
                btn.classList.remove("alarm-active-ready", "alarm-active");

                if (labelEl) {
                    labelEl.textContent = "ALARM MUTED";
                } else {
                    btn.textContent = "🔕 ALARM MUTED";
                }
                if (iconEl) {
                    iconEl.textContent = "🔕";
                }
                btn.title = "ALARM MUTED · AI surveillance remains active (click to unmute)";
            });
        } else {
            allToggleBtns.forEach((btn) => {
                const labelEl = btn.querySelector(".alarm-label") || btn.querySelector("span:not(.alarm-dot):not(.alarm-icon)");
                const iconEl = btn.querySelector(".alarm-icon");

                btn.classList.remove("btn-muted", "alarm-muted");
                btn.classList.add("alarm-active-ready");

                if (labelEl) {
                    labelEl.textContent = "ALARM ON";
                } else {
                    btn.textContent = "🔔 ALARM ON";
                }
                if (iconEl) {
                    iconEl.textContent = "🔔";
                }
                btn.title = "ALARM ON · Real-time audible threat response armed (click to mute)";
            });
        }

        // 2. Video Call alarm control button
        const callBtn = document.getElementById("alarmBtn");
        const callIcon = document.getElementById("alarmIcon");
        const callLabel = document.getElementById("alarmBtnLabel") || (callBtn ? callBtn.querySelector(".control-label") : null);
        if (callBtn) {
            callBtn.classList.toggle("active", muted);
            callBtn.classList.toggle("alarm-muted", muted);
            callBtn.classList.toggle("alarm-active-ready", !muted);
            callBtn.title = muted
                ? "ALARM MUTED · AI surveillance remains active (click to enable audio)"
                : "ALARM ON · Real-time audible threat response armed (click to mute)";
        }
        if (callIcon) {
            callIcon.textContent = muted ? "🔕" : "🔔";
        }
        if (callLabel) {
            callLabel.textContent = muted ? "MUTED" : "ALARM ON";
        }
    }

    // ============================================================
    // TONE GENERATORS (WEB AUDIO API)
    // ============================================================

    /**
     * Synthesize a tone with an envelope.
     */
    function playTone(freq, type, durationMs, startTimeOffsetMs = 0, peakGain = 0.25) {
        const ctx = getAudioContext();
        if (!ctx) return;

        try {
            if (ctx.state === "suspended") {
                ctx.resume().catch(() => {});
            }

            const now = ctx.currentTime + (startTimeOffsetMs / 1000);
            const duration = durationMs / 1000;

            const osc = ctx.createOscillator();
            const gain = ctx.createGain();

            osc.type = type; // 'sine', 'triangle', 'sawtooth'
            osc.frequency.setValueAtTime(freq, now);

            // Envelope: quick attack, sustain, smooth decay
            gain.gain.setValueAtTime(0.0001, now);
            gain.gain.exponentialRampToValueAtTime(peakGain, now + 0.02);
            gain.gain.setValueAtTime(peakGain, now + duration - 0.03);
            gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

            osc.connect(gain);
            gain.connect(ctx.destination);

            osc.start(now);
            osc.stop(now + duration);

            activeOscillators.push(osc);
            osc.onended = () => {
                const idx = activeOscillators.indexOf(osc);
                if (idx !== -1) activeOscillators.splice(idx, 1);
            };
        } catch (err) {
            console.debug("[DeepGuard Buzzer] playTone error:", err);
        }
    }

    /**
     * Stop all active sounding tones immediately.
     */
    function stopAllSounds() {
        activeOscillators.forEach((osc) => {
            try {
                osc.stop();
            } catch (_) {}
        });
        activeOscillators = [];
        clearVisualAlarmIndicators();
    }

    // ============================================================
    // VISUAL ALARM INDICATORS
    // ============================================================

    let visualTimer = null;

    function triggerVisualAlarm(durationMs = 1800) {
        const targets = [
            document.getElementById("callDetectionBanner"),
            document.getElementById("detectionBadge"),
            document.getElementById("verdictBanner"),
            document.getElementById("webcamAlertBanner"),
            document.getElementById("navAlarmPill"),
            document.getElementById("alarmBtn")
        ].filter(Boolean);

        document.querySelectorAll("#alarmToggleBtn, .nav-alarm-toggle").forEach((btn) => {
            targets.push(btn);
            const label = btn.querySelector(".alarm-label") || btn.querySelector("span:not(.alarm-dot):not(.alarm-icon)");
            if (label) {
                label.textContent = "● ALARM ACTIVE";
            }
            btn.title = "● ALARM ACTIVE · THREAT RESPONSE ENGAGED";
        });

        const callLabel = document.getElementById("alarmBtnLabel");
        if (callLabel) {
            callLabel.textContent = "ACTIVE";
        }
        const callBtn = document.getElementById("alarmBtn");
        if (callBtn) {
            callBtn.title = "● ALARM ACTIVE · THREAT RESPONSE ENGAGED";
        }

        targets.forEach((el) => {
            el.classList.add("alarm-active");
        });

        clearTimeout(visualTimer);
        visualTimer = setTimeout(() => {
            clearVisualAlarmIndicators();
        }, durationMs);
    }

    function clearVisualAlarmIndicators() {
        const targets = [
            document.getElementById("callDetectionBanner"),
            document.getElementById("detectionBadge"),
            document.getElementById("verdictBanner"),
            document.getElementById("webcamAlertBanner"),
            document.getElementById("navAlarmPill"),
            document.getElementById("alarmBtn")
        ].filter(Boolean);

        document.querySelectorAll("#alarmToggleBtn, .nav-alarm-toggle").forEach((btn) => {
            targets.push(btn);
        });

        targets.forEach((el) => {
            el.classList.remove("alarm-active");
        });

        updateAllToggleButtons();
    }

    function triggerVisualWarning(durationMs = 1200) {
        const targets = [
            document.getElementById("callDetectionBanner"),
            document.getElementById("detectionBadge"),
            document.getElementById("verdictBanner"),
            document.getElementById("webcamAlertBanner")
        ].filter(Boolean);

        targets.forEach((el) => {
            el.classList.add("warning-active");
        });

        setTimeout(() => {
            targets.forEach((el) => {
                el.classList.remove("warning-active");
            });
        }, durationMs);
    }

    // ============================================================
    // PUBLIC ALARM & WARNING METHODS
    // ============================================================

    /**
     * SUSPICIOUS / MEDIUM RISK:
     * Short dual-chime warning sound (e.g. 580Hz -> 720Hz).
     */
    function playWarning(force = false) {
        if (isMuted()) return false;

        const now = Date.now();
        // Cooldown check (unless forced or upgrading)
        if (!force && now - lastWarningTime < WARNING_COOLDOWN_MS) {
            return false;
        }

        lastWarningTime = now;
        lastTriggeredSeverity = "warning";

        try {
            unlockAudio();
            // Beep 1: 580 Hz for 90ms
            playTone(580, "sine", 90, 0, 0.20);
            // Beep 2: 720 Hz for 110ms after 120ms
            playTone(720, "sine", 110, 130, 0.22);
            triggerVisualWarning(1200);
            return true;
        } catch (err) {
            console.debug("[DeepGuard Buzzer] playWarning error:", err);
            return false;
        }
    }

    /**
     * DEEPFAKE / HIGH / CRITICAL RISK:
     * Strong security alarm buzzer (urgent 3-pulse alternating siren).
     */
    function playAlarm(force = false) {
        if (isMuted()) return false;

        const now = Date.now();
        // Cooldown check (unless forced or escalating from warning)
        const isEscalation = lastTriggeredSeverity !== "alarm";
        if (!force && !isEscalation && now - lastAlarmTime < ALARM_COOLDOWN_MS) {
            return false;
        }

        lastAlarmTime = now;
        lastTriggeredSeverity = "alarm";

        try {
            unlockAudio();

            // Pulse 1: 880 Hz buzzer tone (140ms)
            playTone(880, "sawtooth", 140, 0, 0.28);
            // Pulse 2: 660 Hz buzzer tone (140ms after 170ms)
            playTone(660, "sawtooth", 140, 170, 0.30);
            // Pulse 3: 880 Hz buzzer tone (160ms after 340ms)
            playTone(880, "sawtooth", 160, 340, 0.32);

            // Flashing visual alarm pulse
            triggerVisualAlarm(1800);

            return true;
        } catch (err) {
            console.debug("[DeepGuard Buzzer] playAlarm error:", err);
            return false;
        }
    }

    /**
     * High-level evaluation helper:
     * Dispatches appropriate sound based on verdict / riskLevel / fakeProbability.
     */
    function handleDetectionResult(result) {
        if (!result || typeof result !== "object") return;

        const verdict = String(result.verdict || result.label || "").toUpperCase();
        const riskLevel = String(result.risk_level || "").toUpperCase();
        const fakeProb = Number(result.fake_probability ?? result.overall_fake_probability ?? 0);

        // DEEPFAKE / HIGH / CRITICAL RISK
        if (
            verdict === "DEEPFAKE" ||
            verdict === "FAKE" ||
            riskLevel === "HIGH" ||
            riskLevel === "CRITICAL" ||
            fakeProb >= 0.50
        ) {
            playAlarm();
        }
        // SUSPICIOUS / MEDIUM RISK
        else if (
            verdict === "SUSPICIOUS" ||
            riskLevel === "MEDIUM" ||
            fakeProb >= 0.25
        ) {
            playWarning();
        }
        // REAL: No alarm
        else {
            // Reset severity so future threats alert promptly
            lastTriggeredSeverity = null;
        }
    }

    // ============================================================
    // INITIALIZATION
    // ============================================================

    document.addEventListener("DOMContentLoaded", () => {
        setupUserGestureUnlock();
        updateAllToggleButtons();
    });

    // ============================================================
    // EXPORT
    // ============================================================

    window.DeepGuardBuzzer = {
        initAudio: unlockAudio,
        playWarning,
        playAlarm,
        stop: stopAllSounds,
        isMuted,
        setMuted,
        toggleMute,
        toggleMuteUI: function (btnEl) {
            unlockAudio();
            toggleMute();
            updateAllToggleButtons();
        },
        handleDetectionResult
    };
})();
