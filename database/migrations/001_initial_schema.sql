-- ============================================================
-- 001_initial_schema.sql
-- ============================================================
-- PURPOSE:
--     Creates all database tables for the Banking RAG system.
--     
--     This is the "ground truth" schema. If you ever need to
--     rebuild the database from scratch (new environment, disaster
--     recovery), run this file.
--
-- HOW TO RUN:
--     psql -U postgres -d banking_rag -f database/migrations/001_initial_schema.sql
--
-- WHAT IT CREATES:
--     1. documents         — Parent record for every ingested document
--     2. text_chunks       — Semantic text chunks with embedding references
--     3. table_records     — Structured tables from PDFs/Excel (NOT flattened text)
--     4. image_assets      — Charts/images with AI-generated captions
--     5. email_messages    — Structured emails and announcements
--     6. audit_logs        — Immutable interaction log (append-only)
--     7. user_sessions     — Active sessions with chat history
--
-- ALSO CONFIGURES:
--     - Append-only rules on audit_logs (no UPDATE or DELETE)
--     - Indexes for all frequently queried columns
--     - Comments on every column for documentation
-- ============================================================

-- Enable UUID generation extension (needed for gen_random_uuid())
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ============================================================
-- 1. DOCUMENTS
-- ============================================================
CREATE TABLE IF NOT EXISTS documents (
    -- Primary Key
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    
    -- Source Information
    source_system       VARCHAR(50)     NOT NULL,   -- sharepoint | confluence | jira | email | pdf
    source_url          TEXT,                       -- URL or file path for citations
    source_doc_id       VARCHAR(255),               -- Document ID in the source system
    title               TEXT            NOT NULL,
    
    -- Ownership & Classification  
    department          VARCHAR(100),
    document_type       VARCHAR(50)     NOT NULL,   -- policy | sop | product_guide | regulatory | email | ticket
    sensitivity_level   VARCHAR(30)     NOT NULL DEFAULT 'Internal',  -- Public | Internal | Restricted | Confidential
    allowed_roles       TEXT[]          NOT NULL DEFAULT '{}',        -- RBAC: which roles can access
    
    -- Version Control
    version             VARCHAR(20)     NOT NULL DEFAULT '1.0',
    effective_date      VARCHAR(20),                -- YYYY-MM-DD when this version took effect
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    supersedes_id       UUID,                       -- ID of the document version this replaces
    
    -- Ingestion Tracking
    ingested_by         VARCHAR(100),
    content_hash        VARCHAR(64),                -- SHA-256 of raw content (deduplication)
    page_count          INTEGER,
    
    -- Timestamps
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

-- Indexes (columns used in WHERE clauses)
CREATE INDEX IF NOT EXISTS idx_documents_is_active        ON documents (is_active);
CREATE INDEX IF NOT EXISTS idx_documents_source_system    ON documents (source_system);
CREATE INDEX IF NOT EXISTS idx_documents_department       ON documents (department);
CREATE INDEX IF NOT EXISTS idx_documents_sensitivity      ON documents (sensitivity_level);
CREATE INDEX IF NOT EXISTS idx_documents_allowed_roles    ON documents USING GIN (allowed_roles);

COMMENT ON TABLE  documents IS 'Parent record for every ingested source document. All chunks link back here.';
COMMENT ON COLUMN documents.is_active IS 'FALSE when superseded by a newer version. Never deleted — kept for audit trail.';
COMMENT ON COLUMN documents.allowed_roles IS 'Array of role names that may access this document. Enforced at query time.';
COMMENT ON COLUMN documents.supersedes_id IS 'Points to the Document this version replaces. NULL for first versions.';


-- ============================================================
-- 2. TEXT CHUNKS
-- ============================================================
CREATE TABLE IF NOT EXISTS text_chunks (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    
    -- Parent Link
    document_id         UUID            NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    
    -- Content
    content             TEXT            NOT NULL,   -- The actual text passed to LLM as context
    chunk_index         INTEGER         NOT NULL,   -- Position within document (0-based)
    token_count         INTEGER,
    
    -- Source Position
    page_number         INTEGER,
    section_heading     TEXT,
    
    -- Classification (denormalised from parent for fast filtering — avoids JOIN at query time)
    sensitivity_level   VARCHAR(30)     NOT NULL DEFAULT 'Internal',
    allowed_roles       TEXT[]          NOT NULL DEFAULT '{}',
    department          VARCHAR(100),
    
    -- Version Control
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    
    -- Embedding Reference (links to vector DB record)
    embedding_id        VARCHAR(255),               -- ID in ChromaDB/Milvus
    embedding_model     VARCHAR(100),               -- Which model generated the embedding
    
    -- Timestamps
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_text_chunks_document_id    ON text_chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_text_chunks_is_active      ON text_chunks (is_active);
CREATE INDEX IF NOT EXISTS idx_text_chunks_allowed_roles  ON text_chunks USING GIN (allowed_roles);

COMMENT ON TABLE  text_chunks IS 'Semantic text chunks embedded in the vector DB. Each chunk is 300-500 tokens.';
COMMENT ON COLUMN text_chunks.embedding_id IS 'Links to the vector in ChromaDB/Milvus. Same ID used in both stores.';
COMMENT ON COLUMN text_chunks.allowed_roles IS 'Denormalised from parent document for fast RBAC filtering without JOIN.';


-- ============================================================
-- 3. TABLE RECORDS
-- ============================================================
CREATE TABLE IF NOT EXISTS table_records (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    
    -- Parent Link
    document_id         UUID            NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    
    -- Table Metadata
    table_index         INTEGER         NOT NULL,   -- 0-based index within document
    page_number         INTEGER,
    table_title         TEXT,                       -- Caption/title detected above/below table
    
    -- Structured Data (stored as rows, NOT as flat text)
    column_headers      TEXT[],                     -- ['Fee Code', 'Amount USD', 'Threshold']
    rows_data           JSON            NOT NULL,   -- [{'Fee Code': 'FC001', 'Amount USD': '25.00'}, ...]
    row_count           INTEGER,
    column_count        INTEGER,
    
    -- Natural Language Summary (embedded for semantic discovery)
    summary             TEXT,                       -- LLM-generated description of what the table contains
    summary_embedding_id VARCHAR(255),              -- ID of summary embedding in vector DB
    
    -- Access Control
    sensitivity_level   VARCHAR(30)     NOT NULL DEFAULT 'Internal',
    allowed_roles       TEXT[]          NOT NULL DEFAULT '{}',
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    
    -- Timestamps
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_table_records_document_id  ON table_records (document_id);
CREATE INDEX IF NOT EXISTS idx_table_records_is_active    ON table_records (is_active);
CREATE INDEX IF NOT EXISTS idx_table_records_allowed_roles ON table_records USING GIN (allowed_roles);

COMMENT ON TABLE  table_records IS 'Tables extracted from documents. Stored as structured JSON rows, not flat text. Summary is embedded for semantic lookup.';
COMMENT ON COLUMN table_records.rows_data IS 'List of dicts: [{column_name: value, ...}, ...]. Preserves table structure for accurate LLM reasoning.';
COMMENT ON COLUMN table_records.summary IS 'Plain English description embedded for semantic search. Example: "Wire transfer fee schedule showing amounts by transaction type."';


-- ============================================================
-- 4. IMAGE ASSETS
-- ============================================================
CREATE TABLE IF NOT EXISTS image_assets (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    
    -- Parent Link
    document_id         UUID            NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    
    -- Image Position
    image_index         INTEGER         NOT NULL,
    page_number         INTEGER,
    
    -- File Reference
    file_path           TEXT            NOT NULL,   -- Path in object store (local/S3/Azure Blob)
    file_size_bytes     INTEGER,
    width_px            INTEGER,
    height_px           INTEGER,
    
    -- Content Classification
    image_type          VARCHAR(30)     NOT NULL DEFAULT 'unknown',  -- chart | diagram | photo | screenshot | signature | logo
    chart_type          VARCHAR(30),                                  -- bar | line | pie | scatter (if image_type='chart')
    
    -- Vision-Generated Content
    caption             TEXT,                       -- VLM-generated description (THIS gets embedded)
    extracted_data      JSON,                       -- Structured data from charts: {labels, values, unit}
    caption_model       VARCHAR(100),               -- 'gpt-4o' or 'llava-v1.6'
    
    -- Embedding Reference
    caption_embedding_id VARCHAR(255),              -- ID of caption embedding in vector DB
    
    -- Access Control
    sensitivity_level   VARCHAR(30)     NOT NULL DEFAULT 'Internal',
    allowed_roles       TEXT[]          NOT NULL DEFAULT '{}',
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    
    -- Timestamps
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_image_assets_document_id   ON image_assets (document_id);
CREATE INDEX IF NOT EXISTS idx_image_assets_is_active     ON image_assets (is_active);

COMMENT ON TABLE  image_assets IS 'Charts and images extracted from documents. Caption generated by vision model and embedded for semantic search.';
COMMENT ON COLUMN image_assets.extracted_data IS 'For charts: {labels: [...], values: [...], unit: "..."}. Enables precise numerical answers.';


-- ============================================================
-- 5. EMAIL MESSAGES
-- ============================================================
CREATE TABLE IF NOT EXISTS email_messages (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    
    -- Identity
    message_id          VARCHAR(512)    UNIQUE,     -- RFC 2822 Message-ID (deduplication)
    thread_id           VARCHAR(512),               -- Groups emails in a conversation chain
    
    -- Participants
    sender_email        VARCHAR(255)    NOT NULL,
    sender_name         VARCHAR(255),
    recipient_emails    TEXT[]          NOT NULL DEFAULT '{}',
    cc_emails           TEXT[]          DEFAULT '{}',
    
    -- Content
    subject             TEXT            NOT NULL,
    body_plain          TEXT,                       -- Plain text (preferred for chunking)
    body_html           TEXT,                       -- Original HTML
    sent_at             VARCHAR(50),                -- ISO 8601 timestamp
    
    -- Classification
    email_type          VARCHAR(50)     NOT NULL DEFAULT 'general',  -- policy_announcement | exception_approval | escalation | circular
    is_broadcast        BOOLEAN         NOT NULL DEFAULT FALSE,
    source_system       VARCHAR(50)     NOT NULL DEFAULT 'email',
    
    -- Attachments (linked Document IDs)
    attachment_doc_ids  UUID[]          DEFAULT '{}',
    attachment_names    TEXT[]          DEFAULT '{}',
    
    -- Chunking Reference
    chunk_ids           TEXT[]          DEFAULT '{}',   -- Vector DB chunk IDs for this email body
    
    -- Access Control
    sensitivity_level   VARCHAR(30)     NOT NULL DEFAULT 'Internal',
    allowed_roles       TEXT[]          NOT NULL DEFAULT '{}',
    target_roles        TEXT[]          DEFAULT '{}',
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    
    -- Timestamps
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_email_messages_sender      ON email_messages (sender_email);
CREATE INDEX IF NOT EXISTS idx_email_messages_thread      ON email_messages (thread_id);
CREATE INDEX IF NOT EXISTS idx_email_messages_sent_at     ON email_messages (sent_at);
CREATE INDEX IF NOT EXISTS idx_email_messages_is_active   ON email_messages (is_active);
CREATE INDEX IF NOT EXISTS idx_email_messages_allowed_roles ON email_messages USING GIN (allowed_roles);

COMMENT ON TABLE  email_messages IS 'Structured email/announcement records. Body is chunked and embedded. Attachments become separate Document records.';
COMMENT ON COLUMN email_messages.allowed_roles IS 'Derived from recipient roles for targeted emails; all roles for broadcasts.';
COMMENT ON COLUMN email_messages.target_roles IS 'Intended audience (used for domain routing in RAG engine).';


-- ============================================================
-- 6. AUDIT LOGS (APPEND-ONLY)
-- ============================================================
CREATE TABLE IF NOT EXISTS audit_logs (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    
    -- Who
    user_id             VARCHAR(255)    NOT NULL,
    user_role           VARCHAR(100)    NOT NULL,
    session_id          VARCHAR(255)    NOT NULL,
    
    -- When
    logged_at           VARCHAR(50)     NOT NULL,   -- ISO 8601 with milliseconds
    
    -- What Was Asked
    query_text          TEXT            NOT NULL,
    query_domain        VARCHAR(100),
    query_intent        VARCHAR(100),
    
    -- What Was Retrieved
    retrieved_doc_ids   UUID[]          DEFAULT '{}',
    retrieved_chunk_ids TEXT[]          DEFAULT '{}',
    retrieval_scores    JSON,
    
    -- What Was Answered
    response_hash       VARCHAR(64),                -- SHA-256 of response (not full text)
    response_length_chars INTEGER,
    latency_ms          FLOAT,
    
    -- Security Events
    access_denied       BOOLEAN         NOT NULL DEFAULT FALSE,
    sensitive_query_flag BOOLEAN        NOT NULL DEFAULT FALSE,
    error_occurred      BOOLEAN         NOT NULL DEFAULT FALSE,
    error_type          VARCHAR(100)
    
    -- NOTE: No created_at/updated_at — logged_at IS the timestamp
    -- NOTE: No updated_at — this table is WRITE-ONCE
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_user_id         ON audit_logs (user_id);
CREATE INDEX IF NOT EXISTS idx_audit_logs_session_id      ON audit_logs (session_id);
CREATE INDEX IF NOT EXISTS idx_audit_logs_logged_at       ON audit_logs (logged_at);
CREATE INDEX IF NOT EXISTS idx_audit_logs_sensitive_flag  ON audit_logs (sensitive_query_flag) WHERE sensitive_query_flag = TRUE;

-- APPEND-ONLY ENFORCEMENT
-- These rules prevent anyone (including the app's DB user) from
-- updating or deleting audit log entries.
CREATE OR REPLACE RULE audit_logs_no_update AS
    ON UPDATE TO audit_logs DO INSTEAD NOTHING;

CREATE OR REPLACE RULE audit_logs_no_delete AS
    ON DELETE TO audit_logs DO INSTEAD NOTHING;

COMMENT ON TABLE  audit_logs IS 'APPEND-ONLY. Every user interaction logged here. UPDATE/DELETE blocked by DB rules. Retention: 7+ years.';
COMMENT ON COLUMN audit_logs.response_hash IS 'SHA-256 of response text. Allows verification without storing full response content.';
COMMENT ON COLUMN audit_logs.sensitive_query_flag IS 'Triggers compliance alert when TRUE. Reviewed by compliance team.';


-- ============================================================
-- 7. USER SESSIONS
-- ============================================================
CREATE TABLE IF NOT EXISTS user_sessions (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    
    -- User Identity
    user_id             VARCHAR(255)    NOT NULL,
    user_email          VARCHAR(255),
    user_display_name   VARCHAR(255),
    
    -- Role Binding
    user_role           VARCHAR(100)    NOT NULL,
    role_source         VARCHAR(50)     NOT NULL DEFAULT 'identity_provider',
    
    -- Session State
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    started_at          VARCHAR(50)     NOT NULL,
    ended_at            VARCHAR(50),
    expires_at          VARCHAR(50)     NOT NULL,
    
    -- Chat History (cleared on session end)
    chat_history        JSON            DEFAULT '[]',
    
    -- Connection Metadata
    ip_address          VARCHAR(45),
    user_agent          TEXT,
    
    -- Timestamps
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_user_sessions_user_id      ON user_sessions (user_id);
CREATE INDEX IF NOT EXISTS idx_user_sessions_is_active    ON user_sessions (is_active);

COMMENT ON TABLE  user_sessions IS 'Active user sessions. chat_history is SET TO NULL on session end — sensitive data must not persist.';
COMMENT ON COLUMN user_sessions.chat_history IS 'CLEARED on logout. Provides context for follow-up questions within a session only.';


-- ============================================================
-- Confirmation
-- ============================================================
DO $$
BEGIN
    RAISE NOTICE 'Banking RAG schema created successfully.';
    RAISE NOTICE 'Tables: documents, text_chunks, table_records, image_assets, email_messages, audit_logs, user_sessions';
    RAISE NOTICE 'Append-only rules applied to audit_logs.';
END $$;