"""
DeepGuard — SocketIO Event Handlers

WebRTC signaling server for video call rooms.
"""

import logging
import string
import random
from flask_socketio import SocketIO, emit, join_room, leave_room
from flask import request

logger = logging.getLogger(__name__)

socketio = None

# Active rooms: { room_code: { 'host': sid, 'participants': {sid: username}, 'created_at': str } }
active_rooms = {}


def init_socketio(app):
    """Initialize SocketIO with the Flask app."""
    global socketio
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')
    register_events(socketio)
    logger.info("SocketIO initialized")
    return socketio


def generate_room_code(length=6):
    """Generate a unique room code."""
    chars = string.ascii_uppercase + string.digits
    while True:
        code = ''.join(random.choices(chars, k=length))
        if code not in active_rooms:
            return code


def _close_call_history_for_room(room_code):
    """Best-effort close of the active CallHistory record when a room empties out."""
    try:
        from datetime import datetime
        from flask import current_app

        with current_app.app_context():
            from models.models import db, CallHistory
            try:
                call = (
                    CallHistory.query
                    .filter_by(room_name=room_code)
                    .order_by(CallHistory.start_time.desc())
                    .first()
                )
                if call and call.end_time is None:
                    call.end_time = datetime.utcnow()
                    db.session.commit()
            except Exception:
                db.session.rollback()
    except Exception:
        pass  # CallHistory save is best-effort


def register_events(sio):
    """Register all SocketIO event handlers."""

    @sio.on('connect')
    def on_connect():
        logger.info(f"Client connected: {request.sid}")
        emit('connected', {'sid': request.sid})

    @sio.on('disconnect')
    def on_disconnect():
        sid = request.sid
        logger.info(f"Client disconnected: {sid}")

        # Remove from any rooms
        rooms_to_clean = []
        for code, room in active_rooms.items():
            if sid in room['participants']:
                username = room['participants'][sid]
                del room['participants'][sid]
                # Notify others
                emit('peer_left', {
                    'sid': sid,
                    'username': username,
                    'participants': len(room['participants'])
                }, room=code)
                logger.info(f"User {username} left room {code}")

                if len(room['participants']) == 0:
                    rooms_to_clean.append(code)

        for code in rooms_to_clean:
            active_rooms.pop(code, None)
            logger.info(f"Room {code} closed (empty)")
            _close_call_history_for_room(code)

    @sio.on('create_room')
    def on_create_room(data):
        data = data if isinstance(data, dict) else {}
        username = data.get('username', 'Unknown')
        room_code = generate_room_code()

        active_rooms[room_code] = {
            'host': request.sid,
            'participants': {request.sid: username},
            'created_at': __import__('datetime').datetime.now().isoformat()
        }

        join_room(room_code)

        emit('room_created', {
            'room_code': room_code,
            'is_host': True,
            'participants': 1
        })

        logger.info(f"Room {room_code} created by {username}")

    @sio.on('join_room')
    def on_join_room(data):
        data = data if isinstance(data, dict) else {}
        room_code = str(data.get('room_code', '')).upper().strip()
        username = data.get('username', 'Unknown')

        if room_code not in active_rooms:
            emit('room_error', {'error': 'Room not found. Check the code and try again.'})
            return

        room = active_rooms[room_code]

        if len(room['participants']) >= 10:
            emit('room_error', {'error': 'Room is full (max 10 participants).'})
            return

        # Add to room
        room['participants'][request.sid] = username
        join_room(room_code)

        # Notify existing participants about new peer
        emit('peer_joined', {
            'sid': request.sid,
            'username': username,
            'participants': len(room['participants'])
        }, room=room_code, include_self=False)

        # Send room info to the joining user
        existing_peers = [
            {'sid': sid, 'username': uname}
            for sid, uname in room['participants'].items()
            if sid != request.sid
        ]

        emit('room_joined', {
            'room_code': room_code,
            'is_host': False,
            'participants': len(room['participants']),
            'peers': existing_peers
        })

        logger.info(f"User {username} joined room {room_code} ({len(room['participants'])} participants)")

    @sio.on('leave')
    def on_leave(data):
        data = data if isinstance(data, dict) else {}
        room_code = str(data.get('room_code', '')).upper().strip()
        sid = request.sid

        if room_code in active_rooms and sid in active_rooms[room_code]['participants']:
            username = active_rooms[room_code]['participants'][sid]
            del active_rooms[room_code]['participants'][sid]
            leave_room(room_code)

            emit('peer_left', {
                'sid': sid,
                'username': username,
                'participants': len(active_rooms[room_code]['participants'])
            }, room=room_code)

            if len(active_rooms[room_code]['participants']) == 0:
                del active_rooms[room_code]
                _close_call_history_for_room(room_code)

    # ── WebRTC Signaling ───────────────────────────

    @sio.on('offer')
    def on_offer(data):
        """Forward WebRTC offer to target peer."""
        data = data if isinstance(data, dict) else {}
        target_sid = data.get('target')
        emit('offer', {
            'sdp': data.get('sdp'),
            'sender': request.sid,
            'username': data.get('username', '')
        }, room=target_sid)

    @sio.on('answer')
    def on_answer(data):
        """Forward WebRTC answer to target peer."""
        data = data if isinstance(data, dict) else {}
        target_sid = data.get('target')
        emit('answer', {
            'sdp': data.get('sdp'),
            'sender': request.sid
        }, room=target_sid)

    @sio.on('ice_candidate')
    def on_ice_candidate(data):
        """Forward ICE candidate to target peer."""
        data = data if isinstance(data, dict) else {}
        target_sid = data.get('target')
        emit('ice_candidate', {
            'candidate': data.get('candidate'),
            'sender': request.sid
        }, room=target_sid)

    # ── Deepfake Detection Alerts ──────────────────

    @sio.on('detection_alert')
    def on_detection_alert(data):
        """Broadcast deepfake detection alert to room."""
        data = data if isinstance(data, dict) else {}
        room_code = str(data.get('room_code', '')).upper().strip()
        if room_code in active_rooms:
            emit('detection_alert', {
                'sender': request.sid,
                'username': data.get('username', ''),
                'target_username': data.get('target_username', ''),
                'label': data.get('label', ''),
                'probability': data.get('probability', 0),
                'timestamp': data.get('timestamp', '')
            }, room=room_code)

    # ── In-Call Chat ───────────────────────────────

    @sio.on('chat_message')
    def on_chat_message(data):
        """Broadcast chat message to room (exclude sender)."""
        data = data if isinstance(data, dict) else {}
        room_code = str(data.get('room_code', '')).upper().strip()
        if room_code in active_rooms:
            emit('chat_message', {
                'username': data.get('username', ''),
                'text': data.get('text', ''),
                'timestamp': data.get('timestamp', ''),
                'sender': request.sid
            }, room=room_code, include_self=False)

    # ── Stage 8: Security / Risk Alerts ──────────────────────────────

    @sio.on('security_alert')
    def on_security_alert(data):
        """
        Broadcast a security / risk-level alert to all room participants.

        Expected payload:
            room_code   : str
            username    : str
            risk_level  : 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
            risk_score  : float
            verdict     : 'REAL' | 'SUSPICIOUS' | 'DEEPFAKE'
            timestamp   : str
        """
        data = data if isinstance(data, dict) else {}
        room_code = str(data.get('room_code', '')).upper().strip()

        if room_code in active_rooms:

            risk_level = data.get('risk_level', 'LOW')

            payload = {
                'sender':     request.sid,
                'username':   data.get('username', ''),
                'risk_level': risk_level,
                'risk_score': float(data.get('risk_score', 0.0)),
                'verdict':    data.get('verdict', 'UNKNOWN'),
                'timestamp':  data.get('timestamp', ''),
            }

            # Broadcast to all participants (including sender for own UI update)
            emit('security_alert', payload, room=room_code)

            logger.info(
                f"Security alert in room {room_code} | user={data.get('username')} "
                f"| risk={risk_level} | verdict={data.get('verdict')}"
            )

            # Track alert count in room metadata
            active_rooms[room_code].setdefault('alert_count', 0)
            active_rooms[room_code]['alert_count'] += 1

            # Update max risk level seen
            risk_priority = {'LOW': 0, 'MEDIUM': 1, 'HIGH': 2, 'CRITICAL': 3}
            current_max   = active_rooms[room_code].get('max_risk_level', 'LOW')

            if risk_priority.get(risk_level, 0) > risk_priority.get(current_max, 0):
                active_rooms[room_code]['max_risk_level'] = risk_level

    # ── Stage 11: Call Session Lifecycle ─────────────────────────────

    @sio.on('call_ended')
    def on_call_ended(data):
        """
        Fired by the client when they click End Call.
        Records end time + alert stats to the CallHistory DB record.

        Expected payload:
            call_id         : int (returned by POST /api/calls/start)
            alert_count     : int
            max_risk_level  : str
            participant_count : int
        """
        data = data if isinstance(data, dict) else {}
        call_id = data.get('call_id')

        if not call_id:
            return

        try:
            from datetime import datetime
            from flask import current_app

            with current_app.app_context():
                from models.models import db, CallHistory
                try:
                    call = db.session.get(CallHistory, call_id)

                    if call and call.end_time is None:
                        call.end_time          = datetime.utcnow()
                        call.alert_count       = data.get('alert_count', 0)
                        call.max_risk_level    = data.get('max_risk_level')
                        call.participant_count = data.get('participant_count', call.participant_count)
                        db.session.commit()

                        logger.info(f"Call {call_id} ended | alerts={call.alert_count} | max_risk={call.max_risk_level}")
                except Exception:
                    db.session.rollback()
                    raise

        except Exception:
            logger.warning('Failed to record call_ended', exc_info=True)

