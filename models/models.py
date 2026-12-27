from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(UserMixin, db.Model):
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(30), unique=True, nullable=False)
    email = db.Column(db.String(254), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    avatar_color = db.Column(db.String(20), default='#3498db')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime, nullable=True)
    auth_provider = db.Column(db.String(50), default='local', nullable=True)
    google_id = db.Column(db.String(100), nullable=True)

    videos = db.relationship('Video', backref='user', lazy=True)
    detections = db.relationship('Detection', backref='user', lazy=True)
    reports = db.relationship('Report', backref='user', lazy=True)
    calls = db.relationship('CallHistory', backref='host', lazy=True)
    incidents = db.relationship('IncidentReport', backref='user', lazy=True)

class Video(db.Model):
    __tablename__ = 'videos'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True, index=True)
    filename = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Detection(db.Model):
    __tablename__ = 'detections'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True, index=True)
    video_id = db.Column(db.Integer, db.ForeignKey('videos.id'), nullable=True, index=True)  # linked Video record for uploads
    scan_type = db.Column(db.String(50), nullable=False)  # 'webcam', 'upload', 'videocall'
    label = db.Column(db.String(50), nullable=False)       # 'REAL', 'SUSPICIOUS', 'FAKE', 'DEEPFAKE'
    fake_probability = db.Column(db.Float, nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    faces_detected = db.Column(db.Integer, default=0)
    filename = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    # Advanced detection fields (Stage 6-8)
    risk_level           = db.Column(db.String(20), nullable=True)   # LOW/MEDIUM/HIGH/CRITICAL
    risk_score           = db.Column(db.Float, nullable=True)
    temporal_consistency = db.Column(db.Float, nullable=True)
    verdict_reasoning    = db.Column(db.Text, nullable=True)
    analysis_mode        = db.Column(db.String(20), default='standard')  # 'standard' | 'enhanced'

    results  = db.relationship('DetectionResult', backref='detection', lazy=True, cascade='all, delete-orphan')
    evidence = db.relationship('EvidenceFrame',   backref='detection', lazy=True, cascade='all, delete-orphan')
    incident = db.relationship('IncidentReport',  backref='detection', lazy=True, uselist=False, cascade='all, delete-orphan')

class DetectionResult(db.Model):
    __tablename__ = 'detection_results'
    
    id = db.Column(db.Integer, primary_key=True)
    detection_id = db.Column(db.Integer, db.ForeignKey('detections.id'), nullable=False, index=True)
    face_index = db.Column(db.Integer, nullable=False)
    bbox_x = db.Column(db.Integer, nullable=True)
    bbox_y = db.Column(db.Integer, nullable=True)
    bbox_w = db.Column(db.Integer, nullable=True)
    bbox_h = db.Column(db.Integer, nullable=True)
    label = db.Column(db.String(50), nullable=False)
    fake_probability = db.Column(db.Float, nullable=False)
    confidence = db.Column(db.Float, nullable=False)

class Report(db.Model):
    __tablename__ = 'reports'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    report_data = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class CallHistory(db.Model):
    __tablename__ = 'call_history'
    
    id = db.Column(db.Integer, primary_key=True)
    host_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True, index=True)
    room_name = db.Column(db.String(100), nullable=False)
    start_time = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    end_time = db.Column(db.DateTime, nullable=True)
    participant_count = db.Column(db.Integer, default=1)
    alert_count = db.Column(db.Integer, default=0)        # number of security alerts in call
    max_risk_level = db.Column(db.String(20), nullable=True)  # highest risk seen in call

class SystemLog(db.Model):
    __tablename__ = 'system_logs'
    
    id = db.Column(db.Integer, primary_key=True)
    event_type = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text, nullable=False)
    severity = db.Column(db.String(20), default='INFO')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class EvidenceFrame(db.Model):
    """
    Stage 7 — Stores paths to annotated evidence frames captured
    when a FAKE or SUSPICIOUS verdict is reached.
    """
    __tablename__ = 'evidence_frames'

    id = db.Column(db.Integer, primary_key=True)
    detection_id      = db.Column(db.Integer, db.ForeignKey('detections.id'), nullable=False, index=True)
    frame_number      = db.Column(db.Integer, nullable=False)
    timestamp_seconds = db.Column(db.Float, nullable=True)   # position in video
    filepath          = db.Column(db.String(512), nullable=False)
    fake_probability  = db.Column(db.Float, nullable=False)
    created_at        = db.Column(db.DateTime, default=datetime.utcnow)


class IncidentReport(db.Model):
    """
    Stage 9 — Auto-generated incident report for FAKE/SUSPICIOUS/CRITICAL detections.
    """
    __tablename__ = 'incident_reports'

    id           = db.Column(db.Integer, primary_key=True)
    user_id      = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True, index=True)
    detection_id = db.Column(db.Integer, db.ForeignKey('detections.id'), nullable=True, index=True)
    report_type  = db.Column(db.String(50), nullable=False)   # 'webcam', 'upload', 'videocall'
    risk_level   = db.Column(db.String(20), nullable=False)   # LOW/MEDIUM/HIGH/CRITICAL
    verdict      = db.Column(db.String(50), nullable=False)   # REAL/SUSPICIOUS/DEEPFAKE
    summary_json = db.Column(db.Text, nullable=False)         # JSON blob with full report
    created_at   = db.Column(db.DateTime, default=datetime.utcnow, index=True)
