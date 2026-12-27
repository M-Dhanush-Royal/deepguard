/**
 * DeepGuard — Minimalist Authentication Controller & Background Ambient Canvas
 * 
 * - Single-card login & register handlers
 * - Password visibility toggle
 * - Subtle ambient cybersecurity background canvas (slow grid, scan lines, micro-particles)
 * - Pure backend integration, zero fake technical objects
 */

(function () {
    'use strict';

    // ── Password Visibility Toggle ────────────────────
    window.togglePasswordVisibility = function (fieldId, btn) {
        const input = document.getElementById(fieldId);
        if (!input) return;

        if (input.type === 'password') {
            input.type = 'text';
            btn.innerHTML = '<span>👁️‍🗨️</span>';
            btn.setAttribute('aria-label', 'Hide password');
        } else {
            input.type = 'password';
            btn.innerHTML = '<span>👁️</span>';
            btn.setAttribute('aria-label', 'Show password');
        }
    };

    // ── UI Error Helpers ──────────────────────────────
    function showFormError(el, message) {
        if (!el) return;
        el.textContent = message;
        el.style.display = 'block';
    }

    function clearFormError(el) {
        if (!el) return;
        el.textContent = '';
        el.style.display = 'none';
    }

    // ── Login Submission Handler ──────────────────────
    window.handleLogin = async function (e) {
        e.preventDefault();
        const btn = document.getElementById('loginBtn');
        const errorEl = document.getElementById('loginError');
        clearFormError(errorEl);

        const emailInput = document.getElementById('email');
        const passwordInput = document.getElementById('password');

        const email = emailInput ? emailInput.value.trim() : '';
        const password = passwordInput ? passwordInput.value : '';

        if (!email || !password) {
            showFormError(errorEl, 'Please enter your email and password.');
            return;
        }

        btn.disabled = true;
        const originalText = btn.textContent;
        btn.textContent = 'SIGNING IN...';

        try {
            const res = await fetch('/auth/login', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ email, password })
            });

            const data = await res.json();

            if (!res.ok) {
                showFormError(errorEl, data.error || 'Invalid email or password.');
                btn.disabled = false;
                btn.textContent = originalText;
                return;
            }

            if (data.user) {
                localStorage.setItem('deepguard_user', JSON.stringify(data.user));
            }

            window.location.href = '/';

        } catch (err) {
            showFormError(errorEl, 'Unable to connect to server. Please try again.');
            btn.disabled = false;
            btn.textContent = originalText;
        }
    };

    // ── Register Submission Handler ───────────────────
    window.handleRegister = async function (e) {
        e.preventDefault();
        const btn = document.getElementById('registerBtn');
        const errorEl = document.getElementById('registerError');
        clearFormError(errorEl);

        const usernameInput = document.getElementById('username');
        const emailInput = document.getElementById('email');
        const passwordInput = document.getElementById('password');
        const confirmInput = document.getElementById('confirmPassword');

        const username = usernameInput ? usernameInput.value.trim() : '';
        const email = emailInput ? emailInput.value.trim() : '';
        const password = passwordInput ? passwordInput.value : '';
        const confirmPassword = confirmInput ? confirmInput.value : '';

        if (!username || !email || !password || !confirmPassword) {
            showFormError(errorEl, 'Please fill in all fields.');
            return;
        }

        if (username.length < 3) {
            showFormError(errorEl, 'Full Name must be at least 3 characters.');
            return;
        }

        if (password.length < 6) {
            showFormError(errorEl, 'Password must be at least 6 characters.');
            return;
        }

        if (password !== confirmPassword) {
            showFormError(errorEl, 'Passwords do not match.');
            return;
        }

        btn.disabled = true;
        const originalText = btn.textContent;
        btn.textContent = 'CREATING ACCOUNT...';

        try {
            const res = await fetch('/auth/register', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ username, email, password })
            });

            const data = await res.json();

            if (!res.ok) {
                showFormError(errorEl, data.error || 'Registration failed.');
                btn.disabled = false;
                btn.textContent = originalText;
                return;
            }

            window.location.href = '/login';

        } catch (err) {
            showFormError(errorEl, 'Unable to connect to server. Please try again.');
            btn.disabled = false;
            btn.textContent = originalText;
        }
    };

    // ── Logout Handler ────────────────────────────────
    window.handleLogout = async function () {
        try {
            await fetch('/auth/logout', { method: 'POST' });
        } catch (e) { }

        localStorage.removeItem('deepguard_user');
        window.location.href = '/login';
    };

    // ── Subtle Background Ambient Canvas ──────────────
    function initAuthBackgroundCanvas() {
        const canvas = document.getElementById('authBgCanvas');
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        let width = canvas.width = window.innerWidth;
        let height = canvas.height = window.innerHeight;

        window.addEventListener('resize', () => {
            if (!canvas) return;
            width = canvas.width = window.innerWidth;
            height = canvas.height = window.innerHeight;
        });

        const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

        // Subtle micro-particles
        const particleCount = prefersReducedMotion ? 6 : 18;
        const particles = [];
        for (let i = 0; i < particleCount; i++) {
            particles.push({
                x: Math.random() * width,
                y: Math.random() * height,
                vx: (Math.random() - 0.5) * 0.25,
                vy: (Math.random() - 0.5) * 0.25,
                size: Math.random() * 1.5 + 0.8,
                alpha: Math.random() * 0.15 + 0.05
            });
        }

        let scanY = 0;
        let gridOffsetY = 0;

        function render() {
            ctx.clearRect(0, 0, width, height);

            // 1. Dark ambient background fill
            ctx.fillStyle = '#000000';
            ctx.fillRect(0, 0, width, height);

            // 2. Extremely subtle grid
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.018)';
            ctx.lineWidth = 1;
            const gridSize = 64;

            for (let x = 0; x < width; x += gridSize) {
                ctx.beginPath();
                ctx.moveTo(x, 0);
                ctx.lineTo(x, height);
                ctx.stroke();
            }

            for (let y = (gridOffsetY % gridSize); y < height; y += gridSize) {
                ctx.beginPath();
                ctx.moveTo(0, y);
                ctx.lineTo(width, y);
                ctx.stroke();
            }

            if (!prefersReducedMotion) {
                gridOffsetY += 0.08;
            }

            // 3. Slow moving subtle scan light line
            ctx.save();
            const scanGrad = ctx.createLinearGradient(0, scanY - 30, 0, scanY + 30);
            scanGrad.addColorStop(0, 'rgba(255, 255, 255, 0.00)');
            scanGrad.addColorStop(0.5, 'rgba(255, 255, 255, 0.025)');
            scanGrad.addColorStop(1, 'rgba(255, 255, 255, 0.00)');
            ctx.fillStyle = scanGrad;
            ctx.fillRect(0, scanY - 30, width, 60);
            ctx.restore();

            if (!prefersReducedMotion) {
                scanY += 0.45;
                if (scanY > height + 40) {
                    scanY = -40;
                }
            }

            // 4. Subtle ambient micro-particles
            ctx.fillStyle = '#FFFFFF';
            particles.forEach(p => {
                if (!prefersReducedMotion) {
                    p.x += p.vx;
                    p.y += p.vy;

                    if (p.x < 0) p.x = width;
                    if (p.x > width) p.x = 0;
                    if (p.y < 0) p.y = height;
                    if (p.y > height) p.y = 0;
                }

                ctx.save();
                ctx.globalAlpha = p.alpha;
                ctx.beginPath();
                ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
                ctx.fill();
                ctx.restore();
            });

            if (!prefersReducedMotion) {
                requestAnimationFrame(render);
            }
        }

        render();
    }

    // ── URL Error Parameter Check (OAuth redirects) ──
    function checkUrlError() {
        const urlParams = new URLSearchParams(window.location.search);
        const errorMsg = urlParams.get('error');
        if (errorMsg) {
            const errorEl = document.getElementById('loginError');
            if (errorEl) {
                showFormError(errorEl, decodeURIComponent(errorMsg));
            }
        }
    }

    // ── Initialization ────────────────────────────────
    function init() {
        initAuthBackgroundCanvas();
        checkUrlError();
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }

})();
