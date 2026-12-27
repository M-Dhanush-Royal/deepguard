/**
 * DeepGuard - Secure Video Call
 *
 * WebRTC video calling + live deepfake detection.
 *
 * IMPORTANT:
 *   The trained model remains unchanged.
 *   Detection is performed by the backend:
 *
 *       POST /api/analyze-frame
 *
 * The frontend adds temporal smoothing so that one unstable
 * frame does not immediately declare an entire video fake.
 */

(() => {
    "use strict";

    /*
     * ------------------------------------------------------------
     * WEBRTC STATE
     * ------------------------------------------------------------
     */

    let socket = null;

    let localStream = null;
    let screenStream = null;

    const peerConnections = {};

    const detectionStates = {};

    let roomCode = null;
    let isHost = false;

    let isMuted = false;
    let isCameraOff = false;
    let isScreenSharing = false;

    let isDetecting = true;

    let isChatOpen = false;
    let unreadMessages = 0;

    let callTimerInterval = null;
    let callStartTime = null;

    let callFrameCount = 0;
    let callAlertCount = 0;

    // ── Stage 11: call session tracking ──────────────────────────────
    let callId = null;          // set after POST /api/calls/start
    let callMaxRiskLevel = 'LOW';

    // Per-peer risk tracking: { sid -> { riskLevel, riskScore, verdict } }
    const peerRiskStates = {};

    const RISK_PRIORITY = { LOW: 0, MEDIUM: 1, HIGH: 2, CRITICAL: 3 };

    /*
     * ------------------------------------------------------------
     * DETECTION SETTINGS
     * ------------------------------------------------------------
     */

    const DETECTION_INTERVAL_MS = 2000;

    /*
     * Number of recent backend predictions retained
     * for temporal smoothing.
     */
    const HISTORY_SIZE = 5;

    /*
     * FAKE probability thresholds used for LIVE UI only.
     *
     * These do NOT modify the validated model threshold.
     * They classify the continuously observed stream.
     */
    const LIVE_SUSPICIOUS_THRESHOLD = 0.30;
    const LIVE_FAKE_THRESHOLD = 0.50;

    /*
     * Require multiple recent detections before raising
     * a strong fake alert.
     */
    const FAKE_ALERT_MIN_SAMPLES = 3;

    const ICE_SERVERS = {
        iceServers: [
            {
                urls: "stun:stun.l.google.com:19302"
            },
            {
                urls: "stun:stun1.l.google.com:19302"
            },
            {
                urls: "stun:stun2.l.google.com:19302"
            }
        ]
    };

    (async function loadWebRtcIceServers() {
        try {
            const resp = await fetch("/api/webrtc-config", { credentials: "same-origin" });
            if (!resp.ok) return;
            const cfg = await resp.json();
            if (cfg && Array.isArray(cfg.iceServers) && cfg.iceServers.length > 0) {
                ICE_SERVERS.iceServers = cfg.iceServers;
            }
        } catch (err) {
            console.warn("Using default STUN ICE servers:", err);
        }
    })();

    /*
     * ------------------------------------------------------------
     * HELPERS
     * ------------------------------------------------------------
     */

    function getCurrentUser() {

        try {

            const raw =
                localStorage.getItem(
                    "deepguard_user"
                );

            if (raw) {
                return JSON.parse(raw);
            }

        } catch (error) {

            console.warn(
                "Could not read local user:",
                error
            );
        }

        return {
            username: "Guest"
        };
    }

    function escapeHtml(text) {

        const div =
            document.createElement("div");

        div.textContent =
            String(text ?? "");

        return div.innerHTML;
    }

    function safeNumber(value, fallback = 0) {

        const number =
            Number(value);

        return Number.isFinite(number)
            ? number
            : fallback;
    }

    function clamp01(value) {

        return Math.max(
            0,
            Math.min(
                1,
                safeNumber(value)
            )
        );
    }

    function formatTime(date) {

        return date.toLocaleTimeString(
            [],
            {
                hour: "2-digit",
                minute: "2-digit"
            }
        );
    }

    function showAlert(
        message,
        type = "info",
        duration = 4000
    ) {

        if (
            typeof window.showAlert ===
            "function"
        ) {
            window.showAlert(
                message,
                type,
                duration
            );
        } else {
            console.log(
                `[${type}] ${message}`
            );
        }
    }

    function updateCallState(state) {
        const badge = document.getElementById("callStateBadge");
        const text = document.getElementById("callStateText");
        if (!badge || !text) {
            return;
        }
        badge.className = `videocall-state-badge state-${state.toLowerCase()}`;
        text.textContent = state;
    }

    /*
     * ------------------------------------------------------------
     * SOCKET
     * ------------------------------------------------------------
     */

    function initSocket() {

        if (socket) {
            return;
        }

        if (typeof io !== "function") {

            showAlert(
                "Socket.IO is not loaded.",
                "danger",
                5000
            );

            return;
        }

        socket = io(
            "/",
            {
                transports: [
                    "websocket",
                    "polling"
                ]
            }
        );

        socket.on(
            "connect",
            () => {
                console.log(
                    "DeepGuard signaling connected."
                );
            }
        );

        socket.on(
            "disconnect",
            () => {
                console.log(
                    "DeepGuard signaling disconnected."
                );
            }
        );

        /*
         * Room events
         */

        socket.on(
            "room_created",
            onRoomCreated
        );

        socket.on(
            "room_joined",
            onRoomJoined
        );

        socket.on(
            "room_error",
            onRoomError
        );

        socket.on(
            "peer_joined",
            onPeerJoined
        );

        socket.on(
            "peer_left",
            onPeerLeft
        );

        /*
         * WebRTC signaling
         */

        socket.on(
            "offer",
            onOffer
        );

        socket.on(
            "answer",
            onAnswer
        );

        socket.on(
            "ice_candidate",
            onIceCandidate
        );

        /*
         * Chat
         */

        socket.on(
            "chat_message",
            onChatMessage
        );

        /*
         * Detection alerts
         */

        socket.on(
            "detection_alert",
            onDetectionAlert
        );

        /*
         * Stage 11: security risk alerts
         */

        socket.on(
            "security_alert",
            onSecurityAlert
        );
    }

    /*
     * ------------------------------------------------------------
     * ROOM MANAGEMENT
     * ------------------------------------------------------------
     */

    async function createRoom() {

        if (window.DeepGuardBuzzer) {
            DeepGuardBuzzer.initAudio();
        }

        updateCallState("CONNECTING");

        initSocket();

        if (!socket) {
            updateCallState("READY");
            return;
        }

        const ok =
            await startLocalStream();

        if (!ok) {
            updateCallState("READY");
            return;
        }

        socket.emit(
            "create_room",
            {
                username:
                    getCurrentUser().username
            }
        );
    }

    async function joinRoom() {

        if (window.DeepGuardBuzzer) {
            DeepGuardBuzzer.initAudio();
        }

        const input =
            document.getElementById(
                "joinCodeInput"
            );

        const code =
            input
                ? input.value.trim().toUpperCase()
                : "";

        if (!code || code.length < 4) {

            showAlert(
                "Please enter a valid room code.",
                "danger"
            );

            return;
        }

        updateCallState("CONNECTING");

        initSocket();

        if (!socket) {
            updateCallState("READY");
            return;
        }

        const ok =
            await startLocalStream();

        if (!ok) {
            updateCallState("READY");
            return;
        }

        socket.emit(
            "join_room",
            {
                room_code: code,
                username:
                    getCurrentUser().username
            }
        );
    }

    async function startCallRecord(code) {
        if (!code || callId) return;
        try {
            const resp = await fetch("/api/calls/start", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                credentials: "same-origin",
                body: JSON.stringify({ room_code: code })
            });
            if (resp.ok) {
                const payload = await resp.json();
                if (payload && payload.call_id) {
                    callId = payload.call_id;
                }
            }
        } catch (err) {
            console.debug("Call start log skipped:", err);
        }
    }

    function endCallRecord() {
        const activeCallId = callId;
        if (!activeCallId) return;

        const participantCount = Object.keys(peerConnections).length + 1;
        const payload = {
            call_id: activeCallId,
            alert_count: callAlertCount,
            max_risk_level: callMaxRiskLevel,
            participant_count: participantCount
        };

        if (socket && socket.connected) {
            try {
                socket.emit("call_ended", payload);
            } catch (err) {
                console.debug(err);
            }
        }

        try {
            fetch("/api/calls/end", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                credentials: "same-origin",
                keepalive: true,
                body: JSON.stringify(payload)
            }).catch(() => {});
        } catch (err) {
            console.debug("Call end log skipped:", err);
        }

        callId = null;
        callMaxRiskLevel = "LOW";
    }

    function onRoomCreated(data) {

        roomCode =
            data.room_code;

        isHost = true;

        startCallRecord(roomCode);

        switchToCallView();

        showAlert(
            `Room created. Code: ${roomCode}`,
            "success",
            4000
        );
    }

    function onRoomJoined(data) {

        roomCode =
            data.room_code;

        isHost = false;

        startCallRecord(roomCode);

        switchToCallView();

        setText(
            "participantCount",
            data.participants
        );

        if (
            Array.isArray(data.peers)
        ) {

            data.peers.forEach(
                peer => {

                    createPeerConnection(
                        peer.sid,
                        true,
                        peer.username
                    );
                }
            );
        }
    }

    function onRoomError(data) {

        updateCallState("READY");

        showAlert(
            data?.error ||
            "Room error.",
            "danger",
            5000
        );
    }

    function onPeerJoined(data) {

        setText(
            "participantCount",
            data.participants
        );

        showAlert(
            `${data.username} joined the call.`,
            "success",
            2500
        );

        createPeerConnection(
            data.sid,
            false,
            data.username
        );
    }

    function onPeerLeft(data) {

        setText(
            "participantCount",
            data.participants
        );

        showAlert(
            `${data.username} left the call.`,
            "danger",
            2500
        );

        removePeerConnection(
            data.sid
        );
    }

    /*
     * ------------------------------------------------------------
     * LOCAL CAMERA
     * ------------------------------------------------------------
     */

    async function startLocalStream() {

        try {

            if (
                !navigator.mediaDevices ||
                !navigator.mediaDevices.getUserMedia
            ) {

                showAlert(
                    "Camera access is not supported by this browser.",
                    "danger",
                    5000
                );

                return false;
            }

            localStream =
                await navigator.mediaDevices.getUserMedia(
                    {
                        video: {
                            width: {
                                ideal: 640
                            },
                            height: {
                                ideal: 480
                            },
                            facingMode: "user"
                        },
                        audio: true
                    }
                );

            const localVideo =
                document.getElementById(
                    "localVideo"
                );

            if (localVideo) {

                localVideo.srcObject =
                    localStream;

                localVideo.muted = true;

                try {
                    await localVideo.play();
                } catch (error) {
                    console.debug(
                        "Local video autoplay:",
                        error
                    );
                }
            }

            return true;

        } catch (error) {

            console.error(
                "Camera/microphone error:",
                error
            );

            showAlert(
                "Could not access camera/microphone. Please allow browser permissions.",
                "danger",
                6000
            );

            return false;
        }
    }

    /*
     * ------------------------------------------------------------
     * WEBRTC
     * ------------------------------------------------------------
     */

    function createPeerConnection(
        remoteSid,
        initiator,
        remoteUsername
    ) {

        if (
            peerConnections[remoteSid]
        ) {
            return peerConnections[
                remoteSid
            ];
        }

        const pc =
            new RTCPeerConnection(
                ICE_SERVERS
            );

        peerConnections[
            remoteSid
        ] = pc;

        pc._remoteSid =
            remoteSid;

        pc._remoteUsername =
            remoteUsername ||
            "Peer";

        if (localStream) {

            localStream
                .getTracks()
                .forEach(
                    track => {

                        pc.addTrack(
                            track,
                            localStream
                        );
                    }
                );
        }

        pc.onicecandidate =
            event => {

                if (
                    event.candidate &&
                    socket
                ) {

                    socket.emit(
                        "ice_candidate",
                        {
                            target:
                                remoteSid,
                            candidate:
                                event.candidate
                        }
                    );
                }
            };

        pc.ontrack =
            event => {

                if (
                    event.streams &&
                    event.streams[0]
                ) {

                    addRemoteVideo(
                        remoteSid,
                        event.streams[0],
                        remoteUsername
                    );
                }
            };

        pc.oniceconnectionstatechange =
            () => {

                updateConnectionQuality(
                    pc
                );

                const state =
                    pc.iceConnectionState;

                if (
                    state ===
                    "failed"
                ) {

                    console.warn(
                        "ICE connection failed:",
                        remoteSid
                    );

                    removePeerConnection(
                        remoteSid
                    );

                } else if (
                    state ===
                    "disconnected"
                ) {

                    console.warn(
                        "ICE disconnected:",
                        remoteSid
                    );
                }
            };

        if (initiator) {

            pc.onnegotiationneeded =
                async () => {

                    try {

                        const offer =
                            await pc.createOffer();

                        await pc.setLocalDescription(
                            offer
                        );

                        socket.emit(
                            "offer",
                            {
                                target:
                                    remoteSid,
                                sdp:
                                    pc.localDescription,
                                username:
                                    getCurrentUser().username
                            }
                        );

                    } catch (error) {

                        console.error(
                            "Offer creation failed:",
                            error
                        );
                    }
                };
        }

        return pc;
    }

    function removePeerConnection(
        sid
    ) {

        const pc =
            peerConnections[sid];

        if (pc) {

            try {
                pc.close();
            } catch (error) {
                console.debug(error);
            }

            delete peerConnections[
                sid
            ];
        }

        stopRemoteDetection(sid);

        removeRemoteVideo(sid);
    }

    async function onOffer(data) {

        const pc =
            createPeerConnection(
                data.sender,
                false,
                data.username
            );

        try {

            await pc.setRemoteDescription(
                new RTCSessionDescription(
                    data.sdp
                )
            );

            const answer =
                await pc.createAnswer();

            await pc.setLocalDescription(
                answer
            );

            socket.emit(
                "answer",
                {
                    target:
                        data.sender,
                    sdp:
                        pc.localDescription
                }
            );

        } catch (error) {

            console.error(
                "Offer handling failed:",
                error
            );
        }
    }

    async function onAnswer(data) {

        const pc =
            peerConnections[
            data.sender
            ];

        if (!pc) {
            return;
        }

        try {

            await pc.setRemoteDescription(
                new RTCSessionDescription(
                    data.sdp
                )
            );

        } catch (error) {

            console.error(
                "Answer handling failed:",
                error
            );
        }
    }

    async function onIceCandidate(data) {

        const pc =
            peerConnections[
            data.sender
            ];

        if (
            !pc ||
            !data.candidate
        ) {
            return;
        }

        try {

            await pc.addIceCandidate(
                new RTCIceCandidate(
                    data.candidate
                )
            );

        } catch (error) {

            console.debug(
                "ICE candidate ignored:",
                error
            );
        }
    }

    /*
     * ------------------------------------------------------------
     * CONNECTION QUALITY
     * ------------------------------------------------------------
     */

    function updateConnectionQuality(
        pc
    ) {

        const indicator =
            document.getElementById(
                "connectionIndicator"
            );

        if (!indicator) {
            return;
        }

        const state =
            pc.iceConnectionState;

        indicator.className =
            "connection-indicator";

        if (
            state === "connected" ||
            state === "completed"
        ) {

            indicator.classList.add(
                "quality-good"
            );

            indicator.title =
                "Connection: Excellent";

        } else if (
            state === "checking"
        ) {

            indicator.classList.add(
                "quality-medium"
            );

            indicator.title =
                "Connection: Connecting...";

        } else if (
            state === "disconnected" ||
            state === "failed"
        ) {

            indicator.classList.add(
                "quality-poor"
            );

            indicator.title =
                "Connection: Poor";
        }
    }

    /*
     * ------------------------------------------------------------
     * VIDEO GRID
     * ------------------------------------------------------------
     */

    function addRemoteVideo(
        sid,
        stream,
        username
    ) {

        const existing =
            document.getElementById(
                `video-${sid}`
            );

        if (existing) {

            const existingVideo =
                existing.querySelector(
                    "video"
                );

            if (
                existingVideo &&
                existingVideo.srcObject !== stream
            ) {

                existingVideo.srcObject =
                    stream;
            }

            return;
        }

        const grid =
            document.getElementById(
                "videoGrid"
            );

        if (!grid) {
            return;
        }

        const card =
            document.createElement(
                "div"
            );

        card.className =
            "video-call-card glass-card";

        card.id =
            `video-${sid}`;

        card.innerHTML = `
            <div class="video-call-container">

                <video
                    autoplay
                    playsinline
                ></video>

                <canvas
                    class="detection-overlay-canvas"
                ></canvas>

                <div class="video-call-label">
                    <span>
                        ${escapeHtml(
            username ||
            "Remote Participant"
        )}
                    </span>

                    <span class="call-badge remote-badge">
                        REMOTE PARTICIPANT
                    </span>
                </div>

                <div
                    class="video-detection-badge"
                    id="detect-badge-${sid}"
                    style="display:flex;"
                >
                    <span class="badge-dot"></span>
                    <span class="detect-text">
                        Waiting for detection...
                    </span>
                </div>

            </div>
        `;

        grid.appendChild(card);

        // Sync with Participant Security List
        const secList = document.getElementById("participantSecurityList");
        if (secList && !document.getElementById(`participantRow-${sid}`)) {
            const row = document.createElement("div");
            row.className = "participant-sec-row";
            row.id = `participantRow-${sid}`;
            row.innerHTML = `
                <div class="sec-row-info">
                    <span class="sec-participant-name">${escapeHtml(username || "Remote Participant")}</span>
                    <span class="sec-participant-type">REMOTE STREAM</span>
                </div>
                <div class="sec-row-status" id="participantStatus-${sid}">
                    <span class="status-chip chip-scanning">
                        <span class="chip-dot"></span>
                        <span>ANALYZING</span>
                    </span>
                    <span class="risk-chip chip-low">—</span>
                </div>
            `;
            secList.appendChild(row);
        }

        const video =
            card.querySelector(
                "video"
            );

        if (!video) {
            return;
        }

        video.srcObject =
            stream;

        video.playsInline =
            true;

        video.autoplay =
            true;

        video.muted =
            true;

        video.play().catch(
            error => {
                console.debug(
                    "Remote video play:",
                    error
                );
            }
        );

        /*
         * Start LIVE detection only after
         * the remote video element exists.
         */

        startRemoteDetection(
            sid,
            video,
            username || "Peer"
        );

        updateGridLayout();
    }

    function removeRemoteVideo(
        sid
    ) {

        const card =
            document.getElementById(
                `video-${sid}`
            );

        if (card) {
            card.remove();
        }

        const secRow =
            document.getElementById(
                `participantRow-${sid}`
            );

        if (secRow) {
            secRow.remove();
        }

        delete detectionStates[
            sid
        ];

        updateGridLayout();
    }

    function updateGridLayout() {

        const grid =
            document.getElementById(
                "videoGrid"
            );

        if (!grid) {
            return;
        }

        const count =
            grid.children.length;

        grid.className =
            `video-call-grid grid-${Math.min(
                count,
                4
            )}`;
    }

    /*
     * ------------------------------------------------------------
     * SCREEN SHARING
     * ------------------------------------------------------------
     */

    async function toggleScreenShare() {

        if (isScreenSharing) {

            stopScreenShare();

            return;
        }

        if (!localStream) {

            showAlert(
                "Camera is not active.",
                "danger"
            );

            return;
        }

        try {

            screenStream =
                await navigator.mediaDevices.getDisplayMedia(
                    {
                        video: {
                            cursor: "always"
                        },
                        audio: false
                    }
                );

            const screenTrack =
                screenStream.getVideoTracks()[0];

            if (!screenTrack) {
                return;
            }

            Object.values(
                peerConnections
            ).forEach(
                pc => {

                    const sender =
                        pc.getSenders().find(
                            item =>
                                item.track &&
                                item.track.kind ===
                                "video"
                        );

                    if (sender) {
                        sender.replaceTrack(
                            screenTrack
                        );
                    }
                }
            );

            const localVideo =
                document.getElementById(
                    "localVideo"
                );

            if (localVideo) {

                localVideo.srcObject =
                    screenStream;

                localVideo.play().catch(
                    () => { }
                );
            }

            screenTrack.onended =
                () => {
                    stopScreenShare();
                };

            isScreenSharing =
                true;

            setText(
                "screenIcon",
                "🟢"
            );

            const screenButton =
                document.getElementById(
                    "screenBtn"
                );

            if (screenButton) {
                screenButton.classList.add(
                    "active-green"
                );
            }

            showAlert(
                "Screen sharing started.",
                "success",
                2000
            );

        } catch (error) {

            console.error(
                "Screen sharing error:",
                error
            );

            if (
                error.name !==
                "NotAllowedError"
            ) {

                showAlert(
                    "Screen sharing failed.",
                    "danger",
                    3000
                );
            }
        }
    }

    function stopScreenShare() {

        if (screenStream) {

            screenStream
                .getTracks()
                .forEach(
                    track =>
                        track.stop()
                );

            screenStream = null;
        }

        if (localStream) {

            const videoTrack =
                localStream
                    .getVideoTracks()[0];

            if (videoTrack) {

                Object.values(
                    peerConnections
                ).forEach(
                    pc => {

                        const sender =
                            pc.getSenders().find(
                                item =>
                                    item.track &&
                                    item.track.kind ===
                                    "video"
                            );

                        if (sender) {

                            sender.replaceTrack(
                                videoTrack
                            );
                        }
                    }
                );
            }
        }

        const localVideo =
            document.getElementById(
                "localVideo"
            );

        if (
            localVideo &&
            localStream
        ) {

            localVideo.srcObject =
                localStream;

            localVideo.play().catch(
                () => { }
            );
        }

        isScreenSharing =
            false;

        setText(
            "screenIcon",
            "🖥"
        );

        const screenButton =
            document.getElementById(
                "screenBtn"
            );

        if (screenButton) {
            screenButton.classList.remove(
                "active-green"
            );
        }
    }

    /*
     * ------------------------------------------------------------
     * CHAT
     * ------------------------------------------------------------
     */

    function toggleChatPanel() {

        isChatOpen =
            !isChatOpen;

        const sidebar =
            document.getElementById(
                "chatSidebar"
            );

        if (sidebar) {

            sidebar.classList.toggle(
                "open",
                isChatOpen
            );
        }

        const button =
            document.getElementById(
                "chatToggleBtn"
            );

        if (button) {

            button.classList.toggle(
                "active-green",
                isChatOpen
            );
        }

        if (isChatOpen) {

            unreadMessages =
                0;

            updateUnreadBadge();

            const input =
                document.getElementById(
                    "chatInput"
                );

            if (input) {
                input.focus();
            }
        }
    }

    function sendChatMessage() {

        const input =
            document.getElementById(
                "chatInput"
            );

        if (!input) {
            return;
        }

        const text =
            input.value.trim();

        if (
            !text ||
            !socket ||
            !roomCode
        ) {
            return;
        }

        const user =
            getCurrentUser();

        const message = {
            room_code:
                roomCode,

            username:
                user.username,

            text:
                text,

            timestamp:
                new Date().toISOString()
        };

        socket.emit(
            "chat_message",
            message
        );

        appendChatMessage(
            user.username,
            text,
            true
        );

        input.value =
            "";
    }

    function onChatMessage(
        data
    ) {

        appendChatMessage(
            data.username,
            data.text,
            false
        );

        if (!isChatOpen) {

            unreadMessages++;

            updateUnreadBadge();
        }
    }

    function appendChatMessage(
        username,
        text,
        isSelf
    ) {

        const container =
            document.getElementById(
                "chatMessages"
            );

        if (!container) {
            return;
        }

        const empty =
            container.querySelector(
                ".chat-empty"
            );

        if (empty) {
            empty.remove();
        }

        const message =
            document.createElement(
                "div"
            );

        message.className =
            `chat-msg ${isSelf
                ? "chat-msg-self"
                : "chat-msg-other"
            }`;

        message.innerHTML = `
            <div class="chat-msg-header">
                <span class="chat-msg-author">
                    ${escapeHtml(username)}
                </span>

                <span class="chat-msg-time">
                    ${formatTime(new Date())}
                </span>
            </div>

            <div class="chat-msg-text">
                ${escapeHtml(text)}
            </div>
        `;

        container.appendChild(
            message
        );

        container.scrollTop =
            container.scrollHeight;
    }

    function updateUnreadBadge() {

        const badge =
            document.getElementById(
                "chatUnreadBadge"
            );

        if (!badge) {
            return;
        }

        if (unreadMessages > 0) {

            badge.textContent =
                unreadMessages > 9
                    ? "9+"
                    : String(unreadMessages);

            badge.style.display =
                "flex";

        } else {

            badge.style.display =
                "none";
        }
    }

    /*
     * ------------------------------------------------------------
     * UI
     * ------------------------------------------------------------
     */

    function switchToCallView() {

        const lobby =
            document.getElementById(
                "lobbyView"
            );

        const call =
            document.getElementById(
                "callView"
            );

        if (lobby) {
            lobby.style.display =
                "none";
        }

        if (call) {
            call.style.display =
                "block";
        }

        updateCallState("CONNECTED");

        setText(
            "roomCodeDisplay",
            roomCode
        );

        setText(
            "localUsername",
            getCurrentUser().username ||
            "You"
        );

        setText(
            "secLocalName",
            getCurrentUser().username ||
            "You"
        );

        setText(
            "callDetectionStatus",
            isDetecting
                ? "Active"
                : "Paused"
        );

        startCallTimer();
    }

    function switchToLobbyView() {

        const call =
            document.getElementById(
                "callView"
            );

        const lobby =
            document.getElementById(
                "lobbyView"
            );

        if (call) {
            call.style.display =
                "none";
        }

        if (lobby) {
            lobby.style.display =
                "block";
        }
    }

    /*
     * ------------------------------------------------------------
     * CALL CONTROLS
     * ------------------------------------------------------------
     */

    function toggleMute() {

        if (!localStream) {
            return;
        }

        isMuted =
            !isMuted;

        localStream
            .getAudioTracks()
            .forEach(
                track => {
                    track.enabled =
                        !isMuted;
                }
            );

        setText(
            "muteIcon",
            isMuted
                ? "🔇"
                : "🎤"
        );

        const button =
            document.getElementById(
                "muteBtn"
            );

        if (button) {

            button.classList.toggle(
                "active",
                isMuted
            );
        }
    }

    function toggleCamera() {

        if (!localStream) {
            return;
        }

        isCameraOff =
            !isCameraOff;

        localStream
            .getVideoTracks()
            .forEach(
                track => {
                    track.enabled =
                        !isCameraOff;
                }
            );

        setText(
            "cameraIcon",
            isCameraOff
                ? "🚫"
                : "📷"
        );

        const button =
            document.getElementById(
                "cameraBtn"
            );

        if (button) {

            button.classList.toggle(
                "active",
                isCameraOff
            );
        }
    }

    function toggleDetection() {

        isDetecting =
            !isDetecting;

        setText(
            "detectionIcon",
            isDetecting
                ? "🧠"
                : "⏸"
        );

        const button =
            document.getElementById(
                "detectionBtn"
            );

        if (button) {

            button.classList.toggle(
                "active",
                !isDetecting
            );
        }

        setText(
            "callDetectionStatus",
            isDetecting
                ? "Active"
                : "Paused"
        );

        const status =
            document.getElementById(
                "callDetectionStatus"
            );

        if (status) {

            status.style.color =
                isDetecting
                    ? "var(--accent-green)"
                    : "var(--text-muted)";
        }
    }

    /*
     * ------------------------------------------------------------
     * END CALL
     * ------------------------------------------------------------
     */

    function endCall() {

        if (window.DeepGuardBuzzer) {
            DeepGuardBuzzer.stop();
        }

        endCallRecord();

        isDetecting =
            false;

        Object.keys(
            detectionStates
        ).forEach(
            sid =>
                stopRemoteDetection(
                    sid
                )
        );

        if (screenStream) {
            stopScreenShare();
        }

        if (
            socket &&
            roomCode
        ) {

            try {

                socket.emit(
                    "leave",
                    {
                        room_code:
                            roomCode
                    }
                );

            } catch (error) {
                console.debug(error);
            }
        }

        Object.keys(
            peerConnections
        ).forEach(
            sid =>
                removePeerConnection(
                    sid
                )
        );

        if (localStream) {

            localStream
                .getTracks()
                .forEach(
                    track =>
                        track.stop()
                );

            localStream =
                null;
        }

        if (callTimerInterval) {

            clearInterval(
                callTimerInterval
            );

            callTimerInterval =
                null;
        }

        roomCode =
            null;

        callFrameCount =
            0;

        callAlertCount =
            0;

        isChatOpen =
            false;

        unreadMessages =
            0;

        Object.keys(
            detectionStates
        ).forEach(
            key =>
                delete detectionStates[
                key
                ]
        );

        setText(
            "callFrameCount",
            "0"
        );

        setText(
            "callAlertCount",
            "0"
        );

        const grid =
            document.getElementById(
                "videoGrid"
            );

        if (grid) {

            grid.querySelectorAll(
                ".video-call-card:not(#localVideoCard)"
            ).forEach(
                element =>
                    element.remove()
            );
        }

        const chatMessages =
            document.getElementById(
                "chatMessages"
            );

        if (chatMessages) {

            chatMessages.innerHTML = `
                <div class="chat-empty">
                    <span style="font-size:32px;">
                        💬
                    </span>
                    <p>
                        No messages yet. Say hello!
                    </p>
                </div>
            `;
        }

        // Reset participant security list to just local feed
        const secList = document.getElementById("participantSecurityList");
        if (secList) {
            secList.querySelectorAll(".participant-sec-row:not(#participantRowLocal)").forEach(el => el.remove());
        }

        const alertDetail = document.getElementById("securityAlertDetail");
        if (alertDetail) {
            alertDetail.innerHTML = '<p class="alert-box-empty">No active security threats detected. Live monitoring armed.</p>';
        }

        switchToLobbyView();

        updateCallState("ENDED");
        setTimeout(() => updateCallState("READY"), 2500);

        /*
         * Allow detection again when next call starts.
         */
        isDetecting =
            true;

        showAlert(
            "Call ended.",
            "success",
            2000
        );
    }

    function copyRoomCode() {

        if (!roomCode) {
            return;
        }

        if (
            navigator.clipboard &&
            navigator.clipboard.writeText
        ) {

            navigator.clipboard
                .writeText(roomCode)
                .then(
                    () => {

                        showAlert(
                            `Room code ${roomCode} copied.`,
                            "success",
                            2000
                        );
                    }
                )
                .catch(
                    () => {

                        showAlert(
                            `Room code: ${roomCode}`,
                            "info",
                            4000
                        );
                    }
                );

        } else {

            showAlert(
                `Room code: ${roomCode}`,
                "info",
                4000
            );
        }
    }

    /*
     * ------------------------------------------------------------
     * TIMER
     * ------------------------------------------------------------
     */

    function startCallTimer() {

        if (callTimerInterval) {

            clearInterval(
                callTimerInterval
            );
        }

        callStartTime =
            Date.now();

        const timer =
            document.getElementById(
                "callTimer"
            );

        if (!timer) {
            return;
        }

        timer.textContent =
            "00:00";

        callTimerInterval =
            setInterval(
                () => {

                    const elapsed =
                        Math.floor(
                            (
                                Date.now() -
                                callStartTime
                            ) / 1000
                        );

                    const hours =
                        Math.floor(
                            elapsed / 3600
                        );

                    const minutes =
                        Math.floor(
                            (elapsed % 3600) /
                            60
                        )
                            .toString()
                            .padStart(
                                2,
                                "0"
                            );

                    const seconds =
                        (
                            elapsed % 60
                        )
                            .toString()
                            .padStart(
                                2,
                                "0"
                            );

                    timer.textContent =
                        hours > 0
                            ? `${hours}:${minutes}:${seconds}`
                            : `${minutes}:${seconds}`;

                },
                1000
            );
    }

    /*
     * ------------------------------------------------------------
     * LIVE DETECTION STATE
     * ------------------------------------------------------------
     */

    function getDetectionState(
        sid
    ) {

        if (!detectionStates[sid]) {

            detectionStates[sid] = {

                history: [],

                running: false,

                timerId: null,

                requestInFlight: false,

                lastLabel: "UNKNOWN",

                lastFakeProbability: 0,

                alertLatched: false,

                lastAlertTime: 0,

                captureWidth: 0,

                captureHeight: 0
            };
        }

        return detectionStates[
            sid
        ];
    }

    /*
     * ------------------------------------------------------------
     * START REMOTE DETECTION
     * ------------------------------------------------------------
     */

    function startRemoteDetection(
        sid,
        videoElement,
        username
    ) {

        const state =
            getDetectionState(
                sid
            );

        /*
         * Prevent duplicate intervals.
         */
        if (state.running) {
            return;
        }

        state.running =
            true;

        /*
         * Initial UI.
         */

        updateCallDetection(
            sid,
            {
                label: "UNKNOWN",
                fake_probability: 0,
                confidence: 0
            }
        );

        /*
         * Run once immediately.
         */
        performRemoteDetection(
            sid,
            videoElement,
            username
        );

        /*
         * Continue periodically.
         */
        state.timerId =
            setInterval(
                () => {

                    performRemoteDetection(
                        sid,
                        videoElement,
                        username
                    );

                },
                DETECTION_INTERVAL_MS
            );
    }

    /*
     * ------------------------------------------------------------
     * STOP REMOTE DETECTION
     * ------------------------------------------------------------
     */

    function stopRemoteDetection(
        sid
    ) {

        const state =
            detectionStates[
            sid
            ];

        if (!state) {
            return;
        }

        if (state.timerId) {

            clearInterval(
                state.timerId
            );

            state.timerId =
                null;
        }

        state.running =
            false;

        state.requestInFlight =
            false;
    }

    /*
     * ------------------------------------------------------------
     * CAPTURE + API
     * ------------------------------------------------------------
     */

    async function performRemoteDetection(
        sid,
        videoElement,
        username
    ) {

        if (!isDetecting) {
            return;
        }

        if (!videoElement) {
            return;
        }

        if (
            videoElement.readyState <
            HTMLMediaElement.HAVE_CURRENT_DATA
        ) {
            return;
        }

        if (
            videoElement.videoWidth <= 0 ||
            videoElement.videoHeight <= 0
        ) {
            return;
        }

        const state =
            getDetectionState(
                sid
            );

        /*
         * Do not overlap requests.
         *
         * This prevents a slow backend request from
         * creating multiple simultaneous inferences.
         */

        if (state.requestInFlight) {
            return;
        }

        state.requestInFlight =
            true;

        const canvas =
            document.createElement(
                "canvas"
            );

        /*
         * Keep frame size reasonable.
         * This reduces network traffic and server load.
         */

        const MAX_WIDTH = 640;

        const originalWidth =
            videoElement.videoWidth;

        const originalHeight =
            videoElement.videoHeight;

        let width =
            originalWidth;

        let height =
            originalHeight;

        if (width > MAX_WIDTH) {

            const scale =
                MAX_WIDTH / width;

            width =
                Math.round(
                    width * scale
                );

            height =
                Math.round(
                    height * scale
                );
        }

        canvas.width =
            width;

        canvas.height =
            height;

        const ctx =
            canvas.getContext(
                "2d",
                {
                    willReadFrequently:
                        false
                }
            );

        if (!ctx) {

            state.requestInFlight =
                false;

            return;
        }

        ctx.drawImage(
            videoElement,
            0,
            0,
            width,
            height
        );

        const frameData =
            canvas.toDataURL(
                "image/jpeg",
                0.75
            );

        state.captureWidth = width;
        state.captureHeight = height;

        try {

            const response =
                await fetch(
                    "/api/analyze-frame",
                    {
                        method:
                            "POST",

                        headers: {
                            "Content-Type":
                                "application/json"
                        },

                        credentials:
                            "same-origin",

                        body:
                            JSON.stringify(
                                {
                                    image:
                                        frameData,
                                    source:
                                        "videocall",
                                    peer_id:
                                        sid
                                }
                            )
                    }
                );

            if (!response.ok) {

                throw new Error(
                    `Detection server returned ${response.status}`
                );
            }

            const result =
                await response.json();

            callFrameCount++;

            setText(
                "callFrameCount",
                callFrameCount
            );

            if (
                !result ||
                !Array.isArray(
                    result.predictions
                ) ||
                result.predictions.length === 0
            ) {

                updateCallDetection(
                    sid,
                    {
                        label: "UNKNOWN",
                        fake_probability: 0,
                        confidence: 0
                    }
                );

                return;
            }

            /*
             * IMPORTANT:
             *
             * The API can return multiple faces.
             *
             * Do NOT blindly use predictions[0].
             *
             * We calculate the highest fake probability
             * among detected faces for this frame.
             */

            const framePrediction =
                selectFramePrediction(
                    result.predictions
                );

            /*
             * Store the frame prediction.
             */
            state.history.push(
                {
                    timestamp:
                        Date.now(),

                    fake_probability:
                        clamp01(
                            framePrediction.fake_probability
                        ),

                    real_probability:
                        clamp01(
                            framePrediction.real_probability
                        ),

                    confidence:
                        clamp01(
                            framePrediction.confidence
                        ),

                    label:
                        normalizePredictionLabel(
                            framePrediction.label
                        ),

                    bbox:
                        Array.isArray(
                            framePrediction.bbox
                        )
                            ? framePrediction.bbox
                            : []
                }
            );

            /*
             * Keep only recent frames.
             */
            while (
                state.history.length >
                HISTORY_SIZE
            ) {

                state.history.shift();
            }

            /*
             * Calculate temporal result.
             */
            const smoothed =
                calculateSmoothedPrediction(
                    state.history
                );

            /*
             * Update badge/gauge.
             */
            updateCallDetection(
                sid,
                smoothed
            );

            /*
             * Draw latest detected face boxes.
             */
            drawCallOverlay(
                sid,
                result.predictions
            );

            /*
             * Alert only when the smoothed
             * stream is consistently fake.
             */
            handleLiveDetectionAlert(
                sid,
                username,
                smoothed,
                state
            );

        } catch (error) {

            console.warn(
                "Live detection request failed:",
                error
            );

        } finally {

            state.requestInFlight =
                false;
        }
    }

    /*
     * ------------------------------------------------------------
     * MULTI-FACE SELECTION
     * ------------------------------------------------------------
     */

    function selectFramePrediction(
        predictions
    ) {

        const valid =
            predictions.filter(
                prediction =>
                    prediction &&
                    Number.isFinite(
                        Number(
                            prediction.fake_probability
                        )
                    )
            );

        if (valid.length === 0) {

            return {
                label: "UNKNOWN",
                fake_probability: 0,
                real_probability: 1,
                confidence: 0,
                bbox: []
            };
        }

        /*
         * For security-oriented detection,
         * use the face with the highest fake probability.
         *
         * This prevents a real face from hiding
         * another suspicious/deepfake face in the frame.
         */

        return valid.reduce(
            (
                highest,
                current
            ) => {

                return (
                    Number(
                        current.fake_probability
                    ) >
                    Number(
                        highest.fake_probability
                    )
                )
                    ? current
                    : highest;
            }
        );
    }

    /*
     * ------------------------------------------------------------
     * LABEL NORMALIZATION
     * ------------------------------------------------------------
     */

    function normalizePredictionLabel(
        label
    ) {

        const value =
            String(
                label || ""
            ).toUpperCase();

        if (value === "FAKE" || value === "DEEPFAKE") {
            return "DEEPFAKE";
        }

        if (value === "REAL") {
            return "REAL";
        }

        if (value === "SUSPICIOUS") {
            return "SUSPICIOUS";
        }

        return "UNKNOWN";
    }

    /*
     * ------------------------------------------------------------
     * TEMPORAL SMOOTHING
     * ------------------------------------------------------------
     */

    function calculateSmoothedPrediction(
        history
    ) {

        if (
            !history ||
            history.length === 0
        ) {

            return {
                label: "UNKNOWN",
                fake_probability: 0,
                real_probability: 1,
                confidence: 0
            };
        }

        let fakeSum = 0;
        let realSum = 0;
        let confidenceSum = 0;

        let fakeVotes = 0;
        let realVotes = 0;

        history.forEach(
            item => {

                fakeSum +=
                    clamp01(
                        item.fake_probability
                    );

                realSum +=
                    clamp01(
                        item.real_probability
                    );

                confidenceSum +=
                    clamp01(
                        item.confidence
                    );

                if (
                    item.label === "DEEPFAKE" ||
                    item.label === "FAKE"
                ) {

                    fakeVotes++;

                } else if (
                    item.label === "REAL"
                ) {

                    realVotes++;
                }
            }
        );

        const count =
            history.length;

        const fakeProbability =
            fakeSum / count;

        const realProbability =
            realSum / count;

        const confidence =
            confidenceSum / count;

        let label =
            "SUSPICIOUS";

        /*
         * We deliberately use the smoothed
         * probability rather than one frame.
         */

        if (
            fakeProbability >=
            LIVE_FAKE_THRESHOLD
        ) {

            label =
                "DEEPFAKE";

        } else if (
            fakeProbability <
            LIVE_SUSPICIOUS_THRESHOLD
        ) {

            label =
                "REAL";

        } else {

            label =
                "SUSPICIOUS";
        }

        /*
         * If probabilities are weak but voting is
         * overwhelmingly REAL, preserve REAL.
         */
        if (
            history.length >= 3 &&
            realVotes >= 3 &&
            fakeProbability < 0.40
        ) {

            label =
                "REAL";
        }

        /*
         * If repeated FAKE votes exist,
         * preserve DEEPFAKE.
         */
        if (
            history.length >= 3 &&
            fakeVotes >= 3 &&
            fakeProbability >= 0.40
        ) {

            label =
                "DEEPFAKE";
        }

        return {
            label,
            fake_probability:
                fakeProbability,

            real_probability:
                realProbability,

            confidence:
                confidence
        };
    }

    /*
     * ------------------------------------------------------------
     * LIVE DETECTION UI
     * ------------------------------------------------------------
     */

    function updateCallDetection(
        sid,
        prediction
    ) {

        const label =
            normalizePredictionLabel(
                prediction.label
            );

        const fakeProbability =
            clamp01(
                prediction.fake_probability
            );

        const confidence =
            clamp01(
                prediction.confidence
            );

        const badge =
            document.getElementById(
                `detect-badge-${sid}`
            );

        if (badge) {

            const text =
                badge.querySelector(
                    ".detect-text"
                );

            badge.className =
                "video-detection-badge";

            if (
                label === "REAL"
            ) {

                badge.classList.add(
                    "real"
                );

                if (text) {

                    text.textContent =
                        `✓ Real ${(
                            (1 -
                                fakeProbability) *
                            100
                        ).toFixed(0)}%`;
                }

            } else if (
                label === "DEEPFAKE" ||
                label === "FAKE"
            ) {

                badge.classList.add(
                    "fake"
                );

                if (text) {

                    text.textContent =
                        `⚠ Deepfake ${(
                            fakeProbability *
                            100
                        ).toFixed(0)}%`;
                }

            } else if (
                label === "SUSPICIOUS"
            ) {

                badge.classList.add(
                    "suspicious"
                );

                if (text) {

                    text.textContent =
                        `⚡ Suspicious ${(
                            fakeProbability *
                            100
                        ).toFixed(0)}%`;
                }

            } else {

                if (text) {

                    text.textContent =
                        "Scanning...";
                }
            }

            badge.style.display =
                "flex";
        }

        /*
         * Global gauge.
         */

        const gaugeFill =
            document.getElementById(
                "callGaugeFill"
            );

        const gaugeValue =
            document.getElementById(
                "callGaugeValue"
            );

        const percent =
            fakeProbability *
            100;

        if (gaugeFill) {

            gaugeFill.style.width =
                `${percent}%`;

            gaugeFill.className =
                percent < 30
                    ? "gauge-fill low"
                    : percent < 60
                        ? "gauge-fill medium"
                        : "gauge-fill high";
        }

        if (gaugeValue) {

            gaugeValue.textContent =
                `${percent.toFixed(1)}%`;
        }

        // Sync with Participant Security Status row
        const secStatus =
            document.getElementById(
                `participantStatus-${sid}`
            );

        if (secStatus) {
            if (label === "REAL") {
                secStatus.innerHTML = `
                    <span class="status-chip chip-real">
                        <span class="chip-dot"></span>
                        <span>REAL</span>
                    </span>
                    <span class="risk-chip chip-low">LOW</span>
                `;
            } else if (label === "FAKE") {
                secStatus.innerHTML = `
                    <span class="status-chip chip-danger">
                        <span class="chip-dot"></span>
                        <span>DEEPFAKE</span>
                    </span>
                    <span class="risk-chip chip-high">HIGH</span>
                `;
            } else if (label === "SUSPICIOUS") {
                secStatus.innerHTML = `
                    <span class="status-chip chip-warning">
                        <span class="chip-dot"></span>
                        <span>SUSPICIOUS</span>
                    </span>
                    <span class="risk-chip chip-med">MED</span>
                `;
            }
        }

        // Sync Global Security Status Pill in Call Security Panel
        const statusPill = document.getElementById("callDetectionStatus");
        if (statusPill) {
            statusPill.className = "security-live-status-pill";
            if (label === "FAKE" || percent >= 50) {
                statusPill.classList.add("status-threat");
                statusPill.textContent = "DEEPFAKE DETECTED";
            } else if (label === "SUSPICIOUS" || percent >= 30) {
                statusPill.classList.add("status-suspicious");
                statusPill.textContent = "SUSPICIOUS ACTIVITY";
            } else {
                statusPill.classList.add("status-nominal");
                statusPill.textContent = "SECURITY NOMINAL";
            }
        }
    }

    /*
     * ------------------------------------------------------------
     * LIVE ALERT LOGIC
     * ------------------------------------------------------------
     */

    function handleLiveDetectionAlert(
        sid,
        username,
        prediction,
        state
    ) {

        const now =
            Date.now();

        const fakeProbability =
            clamp01(
                prediction.fake_probability
            );

        /*
         * Need at least 3 samples.
         */
        const enoughSamples =
            state.history.length >=
            FAKE_ALERT_MIN_SAMPLES;

        const strongFake =
            (prediction.label === "DEEPFAKE" || prediction.label === "FAKE") &&
            fakeProbability >=
            LIVE_FAKE_THRESHOLD;

        if (
            enoughSamples &&
            strongFake
        ) {

            /*
             * Avoid repeatedly alerting every 2 seconds.
             */
            const alertCooldown =
                10000;

            const canAlert =
                !state.alertLatched ||
                (
                    now -
                    state.lastAlertTime >
                    alertCooldown
                );

            if (canAlert) {

                callAlertCount++;

                setText(
                    "callAlertCount",
                    callAlertCount
                );

                showCallDetectionBanner(
                    `⚠ DEEPFAKE DETECTED on ${username}'s video — ${(
                        fakeProbability *
                        100
                    ).toFixed(1)}%`,
                    "fake"
                );

                if (window.DeepGuardBuzzer) {
                    DeepGuardBuzzer.playAlarm();
                }

                if (
                    socket &&
                    roomCode
                ) {

                    const riskLevel = fakeProbability >= 0.70 ? "CRITICAL" : "HIGH";
                    if ((RISK_PRIORITY[riskLevel] ?? 0) > (RISK_PRIORITY[callMaxRiskLevel] ?? 0)) {
                        callMaxRiskLevel = riskLevel;
                    }

                    socket.emit(
                        "detection_alert",
                        {
                            room_code:
                                roomCode,

                            username:
                                getCurrentUser()
                                    .username,

                            target_username:
                                username,

                            label:
                                "DEEPFAKE",

                            probability:
                                fakeProbability
                        }
                    );

                    socket.emit(
                        "security_alert",
                        {
                            room_code:
                                roomCode,

                            username:
                                getCurrentUser()
                                    .username,

                            target_username:
                                username,

                            risk_level:
                                riskLevel,

                            risk_score:
                                fakeProbability,

                            verdict:
                                "DEEPFAKE",

                            timestamp:
                                new Date().toISOString()
                        }
                    );
                }

                state.alertLatched =
                    true;

                state.lastAlertTime =
                    now;
            }

        } else if (
            prediction.label ===
            "REAL" &&
            fakeProbability <
            LIVE_SUSPICIOUS_THRESHOLD
        ) {

            /*
             * Once the stream becomes reliably REAL,
             * allow a future fake alert.
             */
            state.alertLatched =
                false;
        }
    }

    /*
     * ------------------------------------------------------------
     * DRAW FACE BOXES
     * ------------------------------------------------------------
     */

    function drawCallOverlay(
        sid,
        predictions
    ) {

        const card =
            document.getElementById(
                `video-${sid}`
            );

        if (!card) {
            return;
        }

        const canvas =
            card.querySelector(
                ".detection-overlay-canvas"
            );

        const video =
            card.querySelector(
                "video"
            );

        if (
            !canvas ||
            !video
        ) {
            return;
        }

        if (
            video.videoWidth <= 0 ||
            video.videoHeight <= 0
        ) {
            return;
        }

        canvas.width =
            video.videoWidth;

        canvas.height =
            video.videoHeight;

        const ctx =
            canvas.getContext(
                "2d"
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

        const peerState = detectionStates[sid];
        const capW = peerState && peerState.captureWidth > 0 ? peerState.captureWidth : canvas.width;
        const capH = peerState && peerState.captureHeight > 0 ? peerState.captureHeight : canvas.height;
        const scaleX = canvas.width / capW;
        const scaleY = canvas.height / capH;

        predictions.forEach(
            prediction => {

                if (
                    !Array.isArray(
                        prediction.bbox
                    ) ||
                    prediction.bbox.length <
                    4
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

                // Prioritize application-level verdict:
                // 1. Prediction attached verdict
                // 2. Derived from fake_probability (0.40 / 0.10)
                // 3. Fallback to model label
                let rawVerdict = prediction.verdict;
                if (!rawVerdict && prediction.fake_probability !== undefined && prediction.fake_probability !== null) {
                    const fp = Number(prediction.fake_probability);
                    if (Number.isFinite(fp)) {
                        rawVerdict = fp >= 0.40 ? 'DEEPFAKE' : (fp >= 0.10 ? 'SUSPICIOUS' : 'REAL');
                    }
                }
                if (!rawVerdict) {
                    rawVerdict = prediction.label;
                }

                const label =
                    normalizePredictionLabel(
                        rawVerdict
                    );

                if (
                    label === "REAL"
                ) {

                    ctx.strokeStyle =
                        "#10b981";

                } else if (
                    label === "DEEPFAKE" ||
                    label === "FAKE"
                ) {

                    ctx.strokeStyle =
                        "#ef4444";

                } else {

                    ctx.strokeStyle =
                        "#f59e0b";
                }

                ctx.lineWidth =
                    3;

                ctx.strokeRect(
                    x,
                    y,
                    w,
                    h
                );
            }
        );
    }

    /*
     * ------------------------------------------------------------
     * DETECTION BANNER
     * ------------------------------------------------------------
     */

    function showCallDetectionBanner(
        text,
        type
    ) {

        const banner =
            document.getElementById(
                "callDetectionBanner"
            );

        const textElement =
            document.getElementById(
                "callDetectionText"
            );

        if (
            !banner ||
            !textElement
        ) {
            return;
        }

        textElement.textContent =
            text;

        banner.className =
            `call-detection-banner ${type}`;

        banner.style.display =
            "flex";

        setTimeout(
            () => {

                /*
                 * Only hide if it is still visible.
                 */
                if (
                    banner.style.display ===
                    "flex"
                ) {

                    banner.style.display =
                        "none";
                }

            },
            5000
        );
    }

    /*
     * ------------------------------------------------------------
     * REMOTE ALERT
     * ------------------------------------------------------------
     */

    function onDetectionAlert(
        data
    ) {

        const me =
            getCurrentUser();

        if (
            data.username ===
            me.username
        ) {
            return;
        }

        const probability =
            clamp01(
                data.probability
            );

        showAlert(
            `⚠ ${data.username} detected deepfake on ${data.target_username}'s feed (${(
                probability * 100
            ).toFixed(1)}%).`,
            "danger",
            5000
        );
    }

    /*
     * ------------------------------------------------------------
     * STAGE 8 & 11: SECURITY RISK ALERT HANDLER
     * ------------------------------------------------------------
     */

    const lastPeerAlerts = {}; // peerKey -> { signature, time }
    const SECURITY_ALERT_COOLDOWN_MS = 4000;

    function onSecurityAlert(data) {
        if (!data || typeof data !== "object") {
            return;
        }

        try {
            const me = getCurrentUser();
            const senderSid = String(data.sender || "");
            const username = String(data.username || "Participant");
            const targetUsername = data.target_username ? String(data.target_username) : "";

            // Normalize risk level and verdict safely
            const rawRisk = String(data.risk_level || "LOW").toUpperCase();
            const riskLevel = ["LOW", "MEDIUM", "HIGH", "CRITICAL"].includes(rawRisk)
                ? rawRisk
                : "LOW";

            const rawVerdict = String(data.verdict || "UNKNOWN").toUpperCase();
            const verdict = ["REAL", "SUSPICIOUS", "DEEPFAKE", "UNKNOWN"].includes(rawVerdict)
                ? rawVerdict
                : "UNKNOWN";

            const riskScore = clamp01(data.risk_score);
            const timestamp = data.timestamp ? String(data.timestamp) : "";

            // Deduplication per peer (prevent identical alert spam within cooldown)
            const peerKey = String(username || senderSid || "general");
            const alertSig = `${riskLevel}:${verdict}:${targetUsername}`;
            const now = Date.now();
            const lastAlert = lastPeerAlerts[peerKey];
            if (
                lastAlert &&
                lastAlert.signature === alertSig &&
                now - lastAlert.time < SECURITY_ALERT_COOLDOWN_MS
            ) {
                return;
            }
            lastPeerAlerts[peerKey] = { signature: alertSig, time: now };

            // Track highest risk level observed during call
            const riskPriority = RISK_PRIORITY[riskLevel] ?? 0;
            const currentMax = RISK_PRIORITY[callMaxRiskLevel] ?? 0;
            if (riskPriority > currentMax) {
                callMaxRiskLevel = riskLevel;
            }

            // Record per-peer risk state
            if (senderSid) {
                peerRiskStates[senderSid] = {
                    riskLevel,
                    riskScore,
                    verdict,
                    username,
                    timestamp
                };

                // Update peer's detection badge if present
                const peerBadge = document.getElementById(`detect-badge-${senderSid}`);
                if (peerBadge) {
                    const textSpan = peerBadge.querySelector(".detect-text");
                    peerBadge.className = "video-detection-badge";
                    if (verdict === "DEEPFAKE" || riskLevel === "CRITICAL" || riskLevel === "HIGH") {
                        peerBadge.classList.add("fake");
                        if (textSpan) {
                            textSpan.textContent = `⚠ ${riskLevel} RISK (${(riskScore * 100).toFixed(0)}%)`;
                        }
                    } else if (verdict === "SUSPICIOUS" || riskLevel === "MEDIUM") {
                        peerBadge.classList.add("suspicious");
                        if (textSpan) {
                            textSpan.textContent = `⚡ Suspicious (${(riskScore * 100).toFixed(0)}%)`;
                        }
                    } else if (verdict === "REAL") {
                        peerBadge.classList.add("real");
                        if (textSpan) {
                            textSpan.textContent = `✓ Safe (${(riskScore * 100).toFixed(0)}%)`;
                        }
                    }
                }
            }

            // Increment alert counter for significant threat/risk detections
            if (
                riskLevel === "HIGH" ||
                riskLevel === "CRITICAL" ||
                verdict === "DEEPFAKE" ||
                verdict === "SUSPICIOUS"
            ) {
                callAlertCount++;
                setText("callAlertCount", callAlertCount);
            }

            // Format human-readable notification text
            const participantLabel = targetUsername
                ? `${username} (target: ${targetUsername})`
                : username;

            const timeLabel = timestamp
                ? ` [${timestamp.includes("T") ? timestamp.split("T")[1].substring(0, 8) : timestamp}]`
                : "";

            let alertEmoji = "ℹ️";
            let bannerType = "real";
            let alertType = "info";

            if (riskLevel === "CRITICAL" || verdict === "DEEPFAKE") {
                alertEmoji = "🚨";
                bannerType = "fake";
                alertType = "danger";
            } else if (riskLevel === "HIGH") {
                alertEmoji = "⚠️";
                bannerType = "fake";
                alertType = "danger";
            } else if (riskLevel === "MEDIUM" || verdict === "SUSPICIOUS") {
                alertEmoji = "⚡";
                bannerType = "fake";
                alertType = "warning";
            }

            const alertMessage = `${alertEmoji} Security Alert: ${riskLevel} RISK | ${verdict} on ${participantLabel} (${(riskScore * 100).toFixed(0)}%)${timeLabel}`;

            // 1. Display in-call banner
            showCallDetectionBanner(alertMessage, bannerType);

            // Update Global Security Status badge in Call Security
            const statusPill = document.getElementById("callDetectionStatus");
            const isThreat = riskLevel === "CRITICAL" || riskLevel === "HIGH" || verdict === "DEEPFAKE";
            const isSuspicious = riskLevel === "MEDIUM" || verdict === "SUSPICIOUS";
            if (statusPill) {
                statusPill.className = "security-live-status-pill";
                if (isThreat) {
                    statusPill.classList.add("status-threat");
                    statusPill.textContent = "DEEPFAKE DETECTED";
                } else if (isSuspicious) {
                    statusPill.classList.add("status-suspicious");
                    statusPill.textContent = "SUSPICIOUS ACTIVITY";
                } else {
                    statusPill.classList.add("status-nominal");
                    statusPill.textContent = "SECURITY NOMINAL";
                }
            }

            // Update Security Alert Detail in Call Security panel
            const alertDetail = document.getElementById("securityAlertDetail");
            if (alertDetail) {
                const badgeClass = isThreat ? "chip-danger" : isSuspicious ? "chip-warning" : "chip-real";
                const cleanTime = timeLabel ? timeLabel.replace(/[\[\]]/g, '').trim() : new Date().toLocaleTimeString();
                alertDetail.innerHTML = `
                    <div class="alert-detail-item">
                        <div class="alert-detail-top">
                            <span class="status-chip ${badgeClass}">
                                <span class="chip-dot"></span>
                                <span>${escapeHtml(verdict)}</span>
                            </span>
                            <span class="risk-chip ${isThreat ? 'chip-high' : isSuspicious ? 'chip-med' : 'chip-low'}">
                                ${escapeHtml(riskLevel)}
                            </span>
                        </div>
                        <div class="alert-detail-meta">
                            <div class="alert-detail-row">
                                <span class="alert-meta-label">SOURCE:</span>
                                <span class="alert-meta-val">${escapeHtml(participantLabel)}</span>
                            </div>
                            <div class="alert-detail-row">
                                <span class="alert-meta-label">SCORE:</span>
                                <span class="alert-meta-val">${(riskScore * 100).toFixed(0)}%</span>
                            </div>
                            <div class="alert-detail-row">
                                <span class="alert-meta-label">TIME:</span>
                                <span class="alert-meta-val">${escapeHtml(cleanTime)}</span>
                            </div>
                        </div>
                    </div>
                `;
            }

            // 2. Trigger audible security buzzer / warning safely
            if (window.DeepGuardBuzzer) {
                DeepGuardBuzzer.handleDetectionResult({
                    verdict,
                    risk_level: riskLevel,
                    fake_probability: riskScore
                });
            }

            // 3. Display floating alert toast (only if not sent by myself to avoid double-toasting)
            if (data.username !== me.username) {
                const cleanTime = timeLabel ? timeLabel.replace(/[\[\]]/g, '').trim() : new Date().toLocaleTimeString();
                if (typeof window.showSecurityAlert === "function") {
                    window.showSecurityAlert({
                        verdict,
                        risk_level: riskLevel,
                        risk_score: riskScore,
                        person: participantLabel,
                        timestamp: cleanTime,
                        message: alertMessage
                    }, 5000);
                } else {
                    showAlert(alertMessage, alertType, 5000);
                }
            }

            console.log(
                `[DeepGuard SecurityAlert] user=${username} risk=${riskLevel} verdict=${verdict} score=${riskScore}`
            );
        } catch (err) {
            console.warn("Error processing security alert:", err);
        }
    }

    /*
     * ------------------------------------------------------------
     * DOM HELPER
     * ------------------------------------------------------------
     */

    function setText(
        id,
        value
    ) {

        const element =
            document.getElementById(
                id
            );

        if (element) {
            element.textContent =
                String(value);
        }
    }

    /*
     * ------------------------------------------------------------
     * PUBLIC FUNCTIONS
     * ------------------------------------------------------------
     */

    window.DeepGuardVideoCall = {

        createRoom,
        joinRoom,

        toggleScreenShare,
        stopScreenShare,

        toggleChatPanel,
        sendChatMessage,

        toggleMute,
        toggleCamera,
        toggleDetection,

        endCall,
        copyRoomCode,
        onSecurityAlert
    };

    /*
     * Existing HTML buttons may call these
     * functions directly through onclick.
     */

    window.createRoom =
        createRoom;

    window.joinRoom =
        joinRoom;

    window.onSecurityAlert =
        onSecurityAlert;

    window.toggleScreenShare =
        toggleScreenShare;

    window.stopScreenShare =
        stopScreenShare;

    window.toggleChatPanel =
        toggleChatPanel;

    window.sendChatMessage =
        sendChatMessage;

    window.toggleMute =
        toggleMute;

    window.toggleCamera =
        toggleCamera;

    window.toggleDetection =
        toggleDetection;

    window.endCall =
        endCall;

    window.copyRoomCode =
        copyRoomCode;

    /*
     * ------------------------------------------------------------
     * CLEANUP
     * ------------------------------------------------------------
     */

    window.addEventListener(
        "beforeunload",
        () => {

            try {
                endCall();
            } catch (error) {
                console.debug(error);
            }
        }
    );

})();