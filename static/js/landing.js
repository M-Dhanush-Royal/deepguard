/**
 * DeepGuard — Public Landing Page Cinematic Animation Engine
 * 
 * Strict Sequence:
 * Page Load -> Hero Sequence
 * Scroll    -> Pipeline Sequence (7 Stages)
 * Scroll    -> Features Stagger (14 Cards)
 * Scroll    -> Multi-Person Tracking Sequence (P1, P2, P3)
 * Scroll    -> Temporal Waveform & Risk Sequence (Low, Med, High, Crit)
 * Scroll    -> Forensic Evidence Sequence (7 Stages)
 * Scroll    -> Video Call Security Sequence (Local, Remote, Threat)
 * Scroll    -> Final CTA Pulse
 * 
 * Supports: prefers-reduced-motion, off-screen canvas pausing, scroll fallback.
 */

(function () {
    'use strict';

    const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    /* ============================================================
       1. HERO SECTION CINEMATIC LOAD SEQUENCE
       ============================================================ */
    function initHeroSequence() {
        const heroSection = document.getElementById('sec-hero');
        if (!heroSection) return;

        // Trigger staggered CSS transitions immediately on DOM load
        setTimeout(() => {
            heroSection.classList.add('hero-loaded');
        }, 50);

        initHeroCanvas();
    }

    let isHeroVisible = true;
    function initHeroCanvas() {
        const canvas = document.getElementById('lpHeroCanvas');
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        let width = canvas.width = canvas.offsetWidth;
        let height = canvas.height = canvas.offsetHeight;

        window.addEventListener('resize', () => {
            if (!canvas) return;
            width = canvas.width = canvas.offsetWidth;
            height = canvas.height = canvas.offsetHeight;
        });

        // Pause animation when hero is scrolled out of view
        if ('IntersectionObserver' in window) {
            const heroObserver = new IntersectionObserver((entries) => {
                entries.forEach(entry => {
                    isHeroVisible = entry.isIntersecting;
                });
            }, { threshold: 0.05 });
            heroObserver.observe(canvas);
        }

        const particleCount = prefersReducedMotion ? 8 : 36;
        const particles = [];
        for (let i = 0; i < particleCount; i++) {
            particles.push({
                x: Math.random() * width,
                y: Math.random() * height,
                vx: (Math.random() - 0.5) * 0.35,
                vy: (Math.random() - 0.5) * 0.35,
                size: Math.random() * 2 + 1,
                alpha: Math.random() * 0.4 + 0.1
            });
        }

        let radarAngle = 0;
        const pointer = { x: width / 2, y: height / 2, active: false };

        const heroSec = document.getElementById('sec-hero');
        if (heroSec && !prefersReducedMotion) {
            heroSec.addEventListener('pointermove', (e) => {
                const rect = heroSec.getBoundingClientRect();
                pointer.x = e.clientX - rect.left;
                pointer.y = e.clientY - rect.top;
                pointer.active = true;
                heroSec.style.setProperty('--mx', `${((pointer.x / Math.max(1, rect.width)) * 100).toFixed(1)}%`);
                heroSec.style.setProperty('--my', `${((pointer.y / Math.max(1, rect.height)) * 100).toFixed(1)}%`);
            }, { passive: true });
            heroSec.addEventListener('pointerleave', () => {
                pointer.active = false;
            }, { passive: true });
        }

        function render() {
            if (isHeroVisible && !prefersReducedMotion) {
                ctx.clearRect(0, 0, width, height);

                // Grid lines
                ctx.strokeStyle = 'rgba(109, 106, 248, 0.06)';
                ctx.lineWidth = 1;

                const gridSize = 50;
                for (let x = 0; x < width; x += gridSize) {
                    ctx.beginPath();
                    ctx.moveTo(x, 0);
                    ctx.lineTo(x, height);
                    ctx.stroke();
                }
                for (let y = 0; y < height; y += gridSize) {
                    ctx.beginPath();
                    ctx.moveTo(0, y);
                    ctx.lineTo(width, y);
                    ctx.stroke();
                }

                // Radar concentric rings
                const centerX = width / 2;
                const centerY = height / 2;
                const maxRadius = Math.min(width, height) * 0.42;

                ctx.strokeStyle = 'rgba(129, 140, 248, 0.14)';
                ctx.beginPath();
                ctx.arc(centerX, centerY, maxRadius * 0.33, 0, Math.PI * 2);
                ctx.arc(centerX, centerY, maxRadius * 0.66, 0, Math.PI * 2);
                ctx.arc(centerX, centerY, maxRadius, 0, Math.PI * 2);
                ctx.stroke();

                // Rotating Radar Sweep
                radarAngle += 0.012;
                ctx.save();
                ctx.beginPath();
                ctx.moveTo(centerX, centerY);
                ctx.arc(centerX, centerY, maxRadius, radarAngle, radarAngle + 0.42);
                ctx.closePath();
                const sweepGrad = ctx.createRadialGradient(centerX, centerY, 0, centerX, centerY, maxRadius);
                sweepGrad.addColorStop(0, 'rgba(109, 106, 248, 0.28)');
                sweepGrad.addColorStop(1, 'rgba(124, 58, 237, 0.00)');
                ctx.fillStyle = sweepGrad;
                ctx.fill();
                ctx.restore();

                // Particles + cursor attraction + proximity links
                for (let i = 0; i < particles.length; i++) {
                    const p = particles[i];
                    if (pointer.active) {
                        const dxp = pointer.x - p.x;
                        const dyp = pointer.y - p.y;
                        const dp = Math.hypot(dxp, dyp);
                        if (dp > 10 && dp < 180) {
                            p.x += (dxp / dp) * 0.25;
                            p.y += (dyp / dp) * 0.25;
                        }
                    }
                    p.x += p.vx;
                    p.y += p.vy;

                    if (p.x < 0) p.x = width;
                    if (p.x > width) p.x = 0;
                    if (p.y < 0) p.y = height;
                    if (p.y > height) p.y = 0;

                    ctx.save();
                    ctx.fillStyle = '#a5b4fc';
                    ctx.globalAlpha = p.alpha;
                    ctx.beginPath();
                    ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.restore();

                    for (let j = i + 1; j < particles.length; j++) {
                        const q = particles[j];
                        const dx = p.x - q.x;
                        const dy = p.y - q.y;
                        const dist = Math.hypot(dx, dy);
                        if (dist < 110) {
                            ctx.strokeStyle = `rgba(109, 106, 248, ${(1 - dist / 110) * 0.14})`;
                            ctx.lineWidth = 1;
                            ctx.beginPath();
                            ctx.moveTo(p.x, p.y);
                            ctx.lineTo(q.x, q.y);
                            ctx.stroke();
                        }
                    }
                }
            }

            if (!prefersReducedMotion) {
                requestAnimationFrame(render);
            }
        }

        render();
    }

    /* ============================================================
       2. SCROLL-TRIGGERED INTERSECTION OBSERVER SYSTEM
       ============================================================ */
    function initScrollObserver() {
        const sections = document.querySelectorAll('.lp-scroll-sec');
        if (!sections || sections.length === 0) return;

        if (prefersReducedMotion) {
            sections.forEach(sec => sec.classList.add('sec-entered'));
            activatePipelineImmediate();
            activateMultiPersonImmediate();
            activateTelemetryImmediate();
            activateForensicsImmediate();
            activateVideoCallImmediate();
            return;
        }

        // Section activation dispatcher
        function activateSection(sec) {
            if (sec.classList.contains('sec-entered')) return;
            sec.classList.add('sec-entered');
            const secType = sec.dataset.section;

            if (secType === 'pipeline') {
                triggerPipelineSequence(sec);
            } else if (secType === 'results') {
                triggerResultsCountUp(sec);
            } else if (secType === 'multiperson') {
                triggerMultiPersonSequence(sec);
            } else if (secType === 'telemetry') {
                triggerTelemetrySequence(sec);
            } else if (secType === 'evidence') {
                triggerForensicSequence(sec);
            } else if (secType === 'videocall') {
                triggerVideoCallSequence(sec);
            }
        }

        if ('IntersectionObserver' in window) {
            const observerOptions = {
                threshold: 0.1,
                rootMargin: '0px 0px -40px 0px'
            };

            const observer = new IntersectionObserver((entries, obs) => {
                entries.forEach(entry => {
                    if (entry.isIntersecting) {
                        activateSection(entry.target);
                        obs.unobserve(entry.target);
                    }
                });
            }, observerOptions);

            sections.forEach(sec => observer.observe(sec));
        } else {
            // Fallback for browsers without IntersectionObserver
            const checkScroll = () => {
                const triggerPoint = window.innerHeight * 0.85;
                sections.forEach(sec => {
                    const rect = sec.getBoundingClientRect();
                    if (rect.top < triggerPoint) {
                        activateSection(sec);
                    }
                });
            };
            window.addEventListener('scroll', checkScroll, { passive: true });
            checkScroll();
        }
    }

    /* ============================================================
       SECTION 2: DETECTION PIPELINE SEQUENTIAL SEQUENCE
       ============================================================ */
    function triggerPipelineSequence(sec) {
        const steps = sec.querySelectorAll('.lp-pipeline-step');
        if (!steps || steps.length === 0) return;

        // Sequence through all 7 stages
        steps.forEach((step, idx) => {
            setTimeout(() => {
                step.classList.add('step-active');
            }, idx * 300);
        });

        // After initial sequence, run a subtle sequential scanner loop
        setTimeout(() => {
            let activeIdx = 0;
            setInterval(() => {
                steps.forEach((st, i) => {
                    st.classList.toggle('step-active', i === activeIdx);
                });
                activeIdx = (activeIdx + 1) % steps.length;
            }, 1400);
        }, steps.length * 300 + 800);
    }

    function activatePipelineImmediate() {
        const steps = document.querySelectorAll('.lp-pipeline-step');
        steps.forEach(st => st.classList.add('step-active'));
    }

    /* ============================================================
       SECTION 4: RESULTS METRIC COUNT-UP (HOME PAGE ONLY)
       ============================================================ */
    function triggerResultsCountUp(sec) {
        const headings = sec.querySelectorAll('.lp-results-grid .lp-card-title');
        headings.forEach((el) => {
            const finalText = el.textContent.trim();
            const match = finalText.match(/^(\d+(?:\.\d+)?)(.*)$/);
            if (!match || prefersReducedMotion) return;
            const target = parseFloat(match[1]);
            const suffix = match[2];
            const decimals = match[1].includes('.') ? match[1].split('.')[1].length : 0;
            const start = performance.now();
            const duration = 900;
            function step(now) {
                const t = Math.min(1, (now - start) / duration);
                const eased = 1 - Math.pow(1 - t, 3);
                el.textContent = (target * eased).toFixed(decimals) + suffix;
                if (t < 1) {
                    requestAnimationFrame(step);
                } else {
                    el.textContent = finalText;
                }
            }
            requestAnimationFrame(step);
        });
    }

    /* ============================================================
       SECTION 4: MULTI-PERSON TARGETING SEQUENCE
       ============================================================ */
    function triggerMultiPersonSequence(sec) {
        const targets = ['p1', 'p2', 'p3'];

        targets.forEach((key, idx) => {
            setTimeout(() => {
                const node = sec.querySelector(`.target-node[data-target="${key}"]`);
                const card = sec.querySelector(`.target-card[data-card="${key}"]`);
                if (node) node.classList.add('target-active');
                if (card) card.classList.add('card-active');
            }, idx * 450 + 200);
        });
    }

    function activateMultiPersonImmediate() {
        document.querySelectorAll('.target-node').forEach(n => n.classList.add('target-active'));
        document.querySelectorAll('.target-card').forEach(c => c.classList.add('card-active'));
    }

    /* ============================================================
       SECTION 5: TEMPORAL WAVEFORM & RISK SEQUENCE
       ============================================================ */
    let isWaveformActive = false;

    function triggerTelemetrySequence(sec) {
        initWaveformCanvas();

        // Staggered Risk Step Activation
        const riskSteps = sec.querySelectorAll('.lp-risk-step');
        riskSteps.forEach((step, idx) => {
            setTimeout(() => {
                step.classList.add('step-active');
            }, idx * 300 + 150);
        });
    }

    function activateTelemetryImmediate() {
        document.querySelectorAll('.lp-risk-step').forEach(s => s.classList.add('step-active'));
        initWaveformCanvas();
    }

    function initWaveformCanvas() {
        const canvas = document.getElementById('lpWaveformCanvas');
        if (!canvas || isWaveformActive) return;
        isWaveformActive = true;

        const ctx = canvas.getContext('2d');
        let width = canvas.width = canvas.offsetWidth;
        let height = canvas.height = canvas.offsetHeight;

        window.addEventListener('resize', () => {
            if (!canvas) return;
            width = canvas.width = canvas.offsetWidth;
            height = canvas.height = canvas.offsetHeight;
        });

        let offset = 0;

        function drawWave() {
            ctx.clearRect(0, 0, width, height);

            // Center baseline
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 4]);
            ctx.beginPath();
            ctx.moveTo(0, height / 2);
            ctx.lineTo(width, height / 2);
            ctx.stroke();
            ctx.setLineDash([]);

            // Threshold reference (0.080 REAL)
            ctx.strokeStyle = 'rgba(245, 158, 11, 0.35)';
            ctx.beginPath();
            ctx.moveTo(0, height * 0.32);
            ctx.lineTo(width, height * 0.32);
            ctx.stroke();

            // Waveform Signal
            ctx.strokeStyle = '#FFFFFF';
            ctx.lineWidth = 2;
            ctx.beginPath();

            const points = 70;
            const sliceWidth = width / points;

            for (let i = 0; i <= points; i++) {
                const x = i * sliceWidth;
                const jitter = Math.sin(i * 0.28 + offset) * 20 + Math.cos(i * 0.55 - offset * 0.6) * 10;
                const y = (height / 2) + jitter;

                if (i === 0) {
                    ctx.moveTo(x, y);
                } else {
                    ctx.lineTo(x, y);
                }
            }
            ctx.stroke();

            if (!prefersReducedMotion) {
                offset += 0.038;
                requestAnimationFrame(drawWave);
            }
        }

        drawWave();
    }

    /* ============================================================
       SECTION 6: EVIDENCE FORENSIC PROGRESSION (7 STAGES)
       ============================================================ */
    function triggerForensicSequence(sec) {
        const steps = sec.querySelectorAll('.lp-forensic-step');
        steps.forEach((step, idx) => {
            setTimeout(() => {
                step.classList.add('fstep-active');
            }, idx * 220 + 100);
        });
    }

    function activateForensicsImmediate() {
        document.querySelectorAll('.lp-forensic-step').forEach(s => s.classList.add('fstep-active'));
    }

    /* ============================================================
       SECTION 7: VIDEO CALL SECURITY SEQUENCE
       ============================================================ */
    function triggerVideoCallSequence(sec) {
        const remotePeer = sec.querySelector('#callPeerRemote');
        if (remotePeer) {
            setTimeout(() => {
                remotePeer.classList.add('threat-alert');
            }, 750);
        }
    }

    function activateVideoCallImmediate() {
        const remotePeer = document.querySelector('#callPeerRemote');
        if (remotePeer) remotePeer.classList.add('threat-alert');
    }

    /* ============================================================
       SMOOTH SCROLL & CARD SPOTLIGHT / HERO PARALLAX
       ============================================================ */
    function initInteractiveEffects() {
        if (!prefersReducedMotion) {
            // Pointer spotlight on pipeline steps & module/result cards
            document.querySelectorAll('.lp-pipeline-step, .lp-feature-card').forEach((card) => {
                card.addEventListener('pointermove', (e) => {
                    const rect = card.getBoundingClientRect();
                    const x = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
                    const y = ((e.clientY - rect.top) / Math.max(1, rect.height)) * 100;
                    card.style.setProperty('--cx', `${x.toFixed(1)}%`);
                    card.style.setProperty('--cy', `${y.toFixed(1)}%`);
                }, { passive: true });
            });

            // Subtle hero scroll depth
            const heroContent = document.querySelector('#sec-hero .lp-hero-content');
            const heroSection = document.getElementById('sec-hero');
            if (heroContent && heroSection) {
                let scrollTicking = false;
                const updateHeroDepth = () => {
                    scrollTicking = false;
                    const h = heroSection.offsetHeight || 700;
                    const y = Math.max(0, Math.min(window.scrollY, h));
                    const p = y / h;
                    heroContent.style.transform = `translate3d(0, ${(y * 0.18).toFixed(1)}px, 0)`;
                    heroContent.style.opacity = `${Math.max(0.15, 1 - p * 0.95).toFixed(3)}`;
                };
                window.addEventListener('scroll', () => {
                    if (!scrollTicking) {
                        scrollTicking = true;
                        requestAnimationFrame(updateHeroDepth);
                    }
                }, { passive: true });
            }
        }

        const exploreBtn = document.getElementById('heroExploreBtn');
        if (!exploreBtn) return;

        exploreBtn.addEventListener('click', (e) => {
            e.preventDefault();
            const target = document.getElementById('pipeline');
            if (target) {
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        });
    }

    /* Document Ready Trigger */
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', () => {
            initHeroSequence();
            initScrollObserver();
            initInteractiveEffects();
        });
    } else {
        initHeroSequence();
        initScrollObserver();
        initInteractiveEffects();
    }

})();
