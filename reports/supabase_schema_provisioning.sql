-- ============================================================
-- DeepGuard — Advanced Supabase PostgreSQL Schema Provisioning
-- Target Database: Supabase PostgreSQL 15+
-- Schema Version: 2.0.0 (Phase 2A Provisioning)
-- Date: September 5, 2026
-- ============================================================

-- Enable required PostgreSQL extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ============================================================
-- 1. MODEL REGISTRY (Provable AI Model Provenance)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.models (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    version_tag VARCHAR(100) UNIQUE NOT NULL,
    architecture VARCHAR(100) NOT NULL,
    weights_path VARCHAR(255) NOT NULL,
    sha256_hash VARCHAR(64) NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    output_convention VARCHAR(50) NOT NULL DEFAULT 'REAL_PROBABILITY',
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    metadata JSONB DEFAULT '{}'::jsonb
);

COMMENT ON TABLE public.models IS 'Registry of deepfake neural detection models for cryptographic forensic reproducibility';

-- Seed frozen model metadata
INSERT INTO public.models (
    model_name,
    version_tag,
    architecture,
    weights_path,
    sha256_hash,
    threshold,
    output_convention,
    is_active,
    metadata
) VALUES 
(
    'EfficientNetB0 + Multi-Scale CBAM Attention',
    'advanced_attention_best',
    'EfficientNetB0 + Spatial/Channel Attention',
    'models/saved/advanced/advanced_attention_best.keras',
    '686ACD661ADE5CD6C80B9DDBE1D1B2D275090BAF5B8C3CA7922E365E51E05B79',
    0.080,
    'REAL_PROBABILITY',
    TRUE,
    '{"parameters": 4971986, "size_mb": 46.07, "validation_auc": 0.9821, "frozen_stage": "Step 3"}'::jsonb
),
(
    'EfficientNetB0 Phase 8C Baseline',
    'phase8c_source_generalized_fixed_best',
    'EfficientNetB0 Backbone',
    'models/saved/deepfake_efficientnetb0_phase8c_source_generalized_fixed_best.keras',
    'B790CB138B9217B0BDC2FAFD613D86333DA0F0A2F7CE59F985E4A34DEFCE7BF6',
    0.034,
    'REAL_PROBABILITY',
    FALSE,
    '{"parameters": 4056265, "frozen_stage": "Phase 8C Baseline"}'::jsonb
)
ON CONFLICT (version_tag) DO UPDATE SET
    threshold = EXCLUDED.threshold,
    sha256_hash = EXCLUDED.sha256_hash,
    is_active = EXCLUDED.is_active;

-- ============================================================
-- 2. USERS (Application User Accounts & Supabase Auth Bridge)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.users (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    auth_user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    username VARCHAR(30) UNIQUE NOT NULL,
    email VARCHAR(254) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    avatar_color VARCHAR(20) DEFAULT '#3498db',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    last_login TIMESTAMPTZ
);

COMMENT ON TABLE public.users IS 'DeepGuard user profiles, supporting both Flask-Login integer IDs and Supabase Auth UUID bridge';

-- ============================================================
-- 3. ANALYSIS CONFIGURATIONS (System Runtime Parameters)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.analysis_configurations (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    config_name VARCHAR(100) UNIQUE NOT NULL,
    model_id BIGINT REFERENCES public.models(id) ON DELETE RESTRICT,
    frame_window_size INT NOT NULL DEFAULT 5,
    min_analyzed_frames INT NOT NULL DEFAULT 3,
    face_confidence_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.50,
    face_tracking_iou DOUBLE PRECISION NOT NULL DEFAULT 0.40,
    uncertainty_low DOUBLE PRECISION NOT NULL DEFAULT 0.024,
    uncertainty_high DOUBLE PRECISION NOT NULL DEFAULT 0.114,
    verdict_real_max DOUBLE PRECISION NOT NULL DEFAULT 0.10,
    verdict_fake_min DOUBLE PRECISION NOT NULL DEFAULT 0.40,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Seed production runtime configuration
INSERT INTO public.analysis_configurations (
    config_name,
    model_id,
    frame_window_size,
    min_analyzed_frames,
    face_confidence_threshold,
    face_tracking_iou,
    uncertainty_low,
    uncertainty_high,
    verdict_real_max,
    verdict_fake_min,
    is_active
) VALUES (
    'production_default_attention',
    (SELECT id FROM public.models WHERE version_tag = 'advanced_attention_best' LIMIT 1),
    5,
    3,
    0.50,
    0.40,
    0.024,
    0.114,
    0.10,
    0.40,
    TRUE
) ON CONFLICT (config_name) DO NOTHING;

-- ============================================================
-- 4. ANALYSIS SESSIONS (Umbrella Session Entity)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.analysis_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    session_type VARCHAR(50) NOT NULL, -- 'webcam', 'upload', 'videocall'
    model_id BIGINT REFERENCES public.models(id) ON DELETE RESTRICT,
    room_name VARCHAR(100),
    start_time TIMESTAMPTZ DEFAULT NOW(),
    end_time TIMESTAMPTZ,
    frames_processed INT DEFAULT 0,
    max_risk_level VARCHAR(20),
    overall_verdict VARCHAR(50),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================
-- 5. VIDEOS (Uploaded Video Files & Cloud Storage Paths)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.videos (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    filename VARCHAR(255) NOT NULL,
    storage_path VARCHAR(512),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================
-- 6. DETECTIONS (Core Scan Records)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.detections (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    video_id BIGINT REFERENCES public.videos(id) ON DELETE SET NULL,
    session_id UUID REFERENCES public.analysis_sessions(id) ON DELETE SET NULL,
    model_id BIGINT REFERENCES public.models(id) ON DELETE RESTRICT,
    scan_type VARCHAR(50) NOT NULL,
    label VARCHAR(50) NOT NULL, -- Application verdict: REAL, SUSPICIOUS, DEEPFAKE
    fake_probability DOUBLE PRECISION NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    faces_detected INT DEFAULT 0,
    filename VARCHAR(255),
    created_at TIMESTAMPTZ DEFAULT NOW(),
    risk_level VARCHAR(20),
    risk_score DOUBLE PRECISION,
    temporal_consistency DOUBLE PRECISION,
    verdict_reasoning TEXT,
    analysis_mode VARCHAR(20) DEFAULT 'standard'
);

-- ============================================================
-- 7. DETECTION RESULTS (Per-Face Multi-Person Analysis)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.detection_results (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    detection_id BIGINT NOT NULL REFERENCES public.detections(id) ON DELETE CASCADE,
    face_index INT NOT NULL,
    person_id INT DEFAULT 0,
    bbox_x INT,
    bbox_y INT,
    bbox_w INT,
    bbox_h INT,
    label VARCHAR(50) NOT NULL, -- Model raw label: REAL / FAKE
    fake_probability DOUBLE PRECISION NOT NULL,
    confidence DOUBLE PRECISION NOT NULL
);

-- ============================================================
-- 8. EVIDENCE FRAMES (Forensic Images in Cloud Object Storage)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.evidence_frames (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    detection_id BIGINT NOT NULL REFERENCES public.detections(id) ON DELETE CASCADE,
    frame_number INT NOT NULL,
    timestamp_seconds DOUBLE PRECISION,
    filepath VARCHAR(512) NOT NULL,
    storage_bucket VARCHAR(100) DEFAULT 'deepguard-evidence',
    storage_path VARCHAR(512),
    storage_url VARCHAR(1024),
    fake_probability DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================
-- 9. RISK ASSESSMENTS (Normalized Breakdown of Risk Scores)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.risk_assessments (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    detection_id BIGINT NOT NULL REFERENCES public.detections(id) ON DELETE CASCADE,
    risk_score DOUBLE PRECISION NOT NULL,
    risk_level VARCHAR(20) NOT NULL,
    fake_contribution DOUBLE PRECISION NOT NULL,       -- Weight: 0.50
    temporal_contribution DOUBLE PRECISION NOT NULL,   -- Weight: 0.25
    uncertainty_contribution DOUBLE PRECISION NOT NULL,-- Weight: 0.15
    multiface_contribution DOUBLE PRECISION NOT NULL,  -- Weight: 0.10
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================
-- 10. INCIDENT REPORTS (Forensic Summaries in Native JSONB)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.incident_reports (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    detection_id BIGINT REFERENCES public.detections(id) ON DELETE CASCADE,
    report_type VARCHAR(50) NOT NULL,
    risk_level VARCHAR(20) NOT NULL,
    verdict VARCHAR(50) NOT NULL,
    summary_json JSONB NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================
-- 11. SECURITY ALERTS (Real-Time Forensic Incident Events)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.security_alerts (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    detection_id BIGINT REFERENCES public.detections(id) ON DELETE CASCADE,
    session_id UUID REFERENCES public.analysis_sessions(id) ON DELETE SET NULL,
    alert_type VARCHAR(50) NOT NULL,
    severity VARCHAR(20) NOT NULL, -- 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'
    verdict VARCHAR(50) NOT NULL,
    risk_level VARCHAR(20) NOT NULL,
    is_acknowledged BOOLEAN DEFAULT FALSE,
    acknowledged_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================
-- 12. CALL HISTORY (WebRTC Encrypted Video Communication)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.call_history (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    host_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    room_name VARCHAR(100) NOT NULL,
    start_time TIMESTAMPTZ DEFAULT NOW(),
    end_time TIMESTAMPTZ,
    participant_count INT DEFAULT 1,
    alert_count INT DEFAULT 0,
    max_risk_level VARCHAR(20)
);

-- ============================================================
-- 13. SYSTEM LOGS (Security Audits & Administrative Events)
-- ============================================================
CREATE TABLE IF NOT EXISTS public.system_logs (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_type VARCHAR(100) NOT NULL,
    description TEXT NOT NULL,
    severity VARCHAR(20) DEFAULT 'INFO',
    ip_address VARCHAR(45),
    user_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    details JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================
-- 14. QUERY-OPTIMIZED B-TREE & GIN INDEXES
-- ============================================================

-- Users
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON public.users(username);
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON public.users(email);
CREATE INDEX IF NOT EXISTS idx_users_auth_user_id ON public.users(auth_user_id);

-- Videos
CREATE INDEX IF NOT EXISTS idx_videos_user_id ON public.videos(user_id);
CREATE INDEX IF NOT EXISTS idx_videos_created_at ON public.videos(created_at DESC);

-- Detections
CREATE INDEX IF NOT EXISTS idx_detections_user_created ON public.detections(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_detections_session_id ON public.detections(session_id);
CREATE INDEX IF NOT EXISTS idx_detections_video_id ON public.detections(video_id);
CREATE INDEX IF NOT EXISTS idx_detections_label ON public.detections(label);
CREATE INDEX IF NOT EXISTS idx_detections_risk_level ON public.detections(risk_level);
CREATE INDEX IF NOT EXISTS idx_detections_model_id ON public.detections(model_id);

-- Detection Results
CREATE INDEX IF NOT EXISTS idx_detection_results_detection_id ON public.detection_results(detection_id);
CREATE INDEX IF NOT EXISTS idx_detection_results_person_id ON public.detection_results(person_id);

-- Evidence Frames
CREATE INDEX IF NOT EXISTS idx_evidence_frames_detection_prob ON public.evidence_frames(detection_id, fake_probability DESC);

-- Risk Assessments
CREATE INDEX IF NOT EXISTS idx_risk_assessments_detection_id ON public.risk_assessments(detection_id);

-- Incident Reports
CREATE INDEX IF NOT EXISTS idx_incident_reports_user_created ON public.incident_reports(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_incident_reports_detection_id ON public.incident_reports(detection_id);
CREATE INDEX IF NOT EXISTS idx_incident_reports_verdict ON public.incident_reports(verdict);
CREATE INDEX IF NOT EXISTS idx_incident_reports_risk_level ON public.incident_reports(risk_level);
CREATE INDEX IF NOT EXISTS idx_incident_reports_summary_gin ON public.incident_reports USING gin(summary_json);

-- Security Alerts
CREATE INDEX IF NOT EXISTS idx_security_alerts_detection_id ON public.security_alerts(detection_id);
CREATE INDEX IF NOT EXISTS idx_security_alerts_created_at ON public.security_alerts(created_at DESC);

-- Call History
CREATE INDEX IF NOT EXISTS idx_call_history_host_start ON public.call_history(host_id, start_time DESC);
CREATE INDEX IF NOT EXISTS idx_call_history_room_name ON public.call_history(room_name);

-- System Logs
CREATE INDEX IF NOT EXISTS idx_system_logs_created_at ON public.system_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_system_logs_event_type ON public.system_logs(event_type);

-- ============================================================
-- 15. ROW LEVEL SECURITY (RLS) POLICIES
-- ============================================================

ALTER TABLE public.users ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.videos ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.analysis_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.detections ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.detection_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.evidence_frames ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.risk_assessments ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.incident_reports ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.security_alerts ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.call_history ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.system_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.models ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.analysis_configurations ENABLE ROW LEVEL SECURITY;

-- Service role full access policy for DeepGuard backend APIs
DO $$
DECLARE
    tbl text;
    tbls text[] := ARRAY[
        'users', 'videos', 'analysis_sessions', 'detections', 'detection_results',
        'evidence_frames', 'risk_assessments', 'incident_reports', 'security_alerts',
        'call_history', 'system_logs', 'models', 'analysis_configurations'
    ];
BEGIN
    FOREACH tbl IN ARRAY tbls LOOP
        EXECUTE format('DROP POLICY IF EXISTS "service_role_all_%I" ON public.%I', tbl, tbl);
        EXECUTE format('CREATE POLICY "service_role_all_%I" ON public.%I FOR ALL TO service_role USING (true) WITH CHECK (true)', tbl, tbl);
    END LOOP;
END $$;

-- Public read access for model registry and configurations
DROP POLICY IF EXISTS "public_read_models" ON public.models;
CREATE POLICY "public_read_models" ON public.models FOR SELECT USING (true);

DROP POLICY IF EXISTS "public_read_configurations" ON public.analysis_configurations;
CREATE POLICY "public_read_configurations" ON public.analysis_configurations FOR SELECT USING (true);

-- Authenticated tenant isolation policies (matching auth.uid())
DROP POLICY IF EXISTS "users_view_own" ON public.users;
CREATE POLICY "users_view_own" ON public.users FOR SELECT USING (auth.uid() = auth_user_id);

DROP POLICY IF EXISTS "users_view_own_videos" ON public.videos;
CREATE POLICY "users_view_own_videos" ON public.videos FOR ALL USING (
    auth.uid() = (SELECT auth_user_id FROM public.users WHERE id = videos.user_id)
);

DROP POLICY IF EXISTS "users_view_own_detections" ON public.detections;
CREATE POLICY "users_view_own_detections" ON public.detections FOR ALL USING (
    user_id IS NULL OR auth.uid() = (SELECT auth_user_id FROM public.users WHERE id = detections.user_id)
);

DROP POLICY IF EXISTS "users_view_own_incidents" ON public.incident_reports;
CREATE POLICY "users_view_own_incidents" ON public.incident_reports FOR ALL USING (
    user_id IS NULL OR auth.uid() = (SELECT auth_user_id FROM public.users WHERE id = incident_reports.user_id)
);

DROP POLICY IF EXISTS "users_view_own_calls" ON public.call_history;
CREATE POLICY "users_view_own_calls" ON public.call_history FOR ALL USING (
    host_id IS NULL OR auth.uid() = (SELECT auth_user_id FROM public.users WHERE id = call_history.host_id)
);

-- ============================================================
-- 16. SUPABASE STORAGE BUCKETS CONFIGURATION (SQL Definition)
-- ============================================================
INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES 
    ('deepguard-evidence', 'deepguard-evidence', false, 10485760, ARRAY['image/jpeg', 'image/png', 'image/webp']),
    ('deepguard-videos', 'deepguard-videos', false, 104857600, ARRAY['video/mp4', 'video/avi', 'video/quicktime', 'video/x-matroska', 'video/webm']),
    ('deepguard-reports', 'deepguard-reports', false, 10485760, ARRAY['application/pdf', 'application/json'])
ON CONFLICT (id) DO NOTHING;

-- Storage RLS: Private bucket policies
DROP POLICY IF EXISTS "service_role_storage_all" ON storage.objects;
CREATE POLICY "service_role_storage_all" ON storage.objects FOR ALL TO service_role USING (true) WITH CHECK (true);
