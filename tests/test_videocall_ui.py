import pytest
from app import create_app
from models.models import User, db


@pytest.fixture
def auth_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.first()
        if not user:
            user = User(username="call_tester", email="call_tester@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_videocall_requires_auth():
    """Unauthenticated access to /videocall must redirect to login."""
    app = create_app({'TESTING': True})
    with app.test_client() as client:
        resp = client.get('/videocall')
        assert resp.status_code == 302
        assert '/login' in resp.headers.get('Location', '')


def test_videocall_page_renders_with_header(auth_client):
    """Ensure /videocall renders with compact header and approved title/subtitle."""
    client, app, user_id = auth_client
    res = client.get("/videocall")
    assert res.status_code == 200
    html = res.data.decode("utf-8")

    # Title & subtitle
    assert "SECURE VIDEO CALL" in html
    assert "Real-time deepfake protection during video communication." in html

    # Call state badge initialized to READY
    assert 'id="callStateBadge"' in html
    assert 'id="callStateText"' in html
    assert "READY" in html


def test_videocall_lobby_components(auth_client):
    """Ensure Lobby View has create and join room actions with correct handlers and inputs."""
    client, app, user_id = auth_client
    res = client.get("/videocall")
    html = res.data.decode("utf-8")

    assert 'id="lobbyView"' in html
    assert "Create Secure Room" in html
    assert 'id="createRoomBtn"' in html
    assert 'onclick="createRoom()"' in html

    assert "Join Existing Room" in html
    assert 'id="joinCodeInput"' in html
    assert 'id="joinRoomBtn"' in html
    assert 'onclick="joinRoom()"' in html


def test_videocall_main_stage_and_controls(auth_client):
    """Ensure Call View has WebRTC video elements, dominant stage, and full call controls."""
    client, app, user_id = auth_client
    res = client.get("/videocall")
    html = res.data.decode("utf-8")

    assert 'id="callView"' in html

    # Session bar
    assert 'id="roomCodeDisplay"' in html
    assert 'id="connectionIndicator"' in html
    assert 'id="participantCount"' in html
    assert 'id="callTimer"' in html

    # Video grid & local stream
    assert 'id="videoGrid"' in html
    assert 'id="localVideoCard"' in html
    assert 'id="localVideo"' in html
    assert 'id="localUsername"' in html

    # Distinction for YOU
    assert "local-badge" in html
    assert "YOU" in html

    # Call controls
    assert 'id="muteBtn"' in html
    assert 'id="cameraBtn"' in html
    assert 'id="screenBtn"' in html
    assert 'id="detectionBtn"' in html
    assert 'id="alarmBtn"' in html
    assert 'id="chatToggleBtn"' in html
    assert "end-call" in html
    assert 'onclick="endCall()"' in html


def test_videocall_security_panel_and_alerts(auth_client):
    """Ensure Call Security panel, threat gauge, participant status, and alert banner exist."""
    client, app, user_id = auth_client
    res = client.get("/videocall")
    html = res.data.decode("utf-8")

    assert 'id="callDetectionPanel"' in html

    # Status, frames, alerts, gauge
    assert 'id="callDetectionStatus"' in html
    assert 'id="callFrameCount"' in html
    assert 'id="callAlertCount"' in html
    assert 'id="callGaugeFill"' in html
    assert 'id="callGaugeValue"' in html

    # Participant security list
    assert 'id="participantSecurityList"' in html
    assert 'id="participantRowLocal"' in html
    assert 'id="secLocalName"' in html

    # Alert elements
    assert 'id="callDetectionBanner"' in html
    assert 'id="callDetectionText"' in html
    assert 'id="securityAlertBox"' in html
    assert 'id="securityAlertDetail"' in html


def test_videocall_no_unapproved_colors_in_template(auth_client):
    """Ensure template does not have inline cyan, purple, or colorful gradients."""
    client, app, user_id = auth_client
    res = client.get("/videocall")
    html = res.data.decode("utf-8")
    assert "rgba(0, 240, 255" not in html
    assert "rgba(139, 92, 246" not in html
    assert "gradient-text" not in html


def test_webrtc_config_endpoint(auth_client):
    """Ensure /api/webrtc-config returns STUN servers and optional TURN config when set."""
    client, app, user_id = auth_client
    res = client.get("/api/webrtc-config")
    assert res.status_code == 200
    data = res.get_json()
    assert "iceServers" in data
    assert len(data["iceServers"]) >= 3

    app.config["TURN_URL"] = "turn:turn.example.com:3478"
    app.config["TURN_USERNAME"] = "demo"
    app.config["TURN_CREDENTIAL"] = "secret"
    res2 = client.get("/api/webrtc-config")
    assert res2.status_code == 200
    data2 = res2.get_json()
    assert any(s.get("urls") == "turn:turn.example.com:3478" for s in data2["iceServers"])
