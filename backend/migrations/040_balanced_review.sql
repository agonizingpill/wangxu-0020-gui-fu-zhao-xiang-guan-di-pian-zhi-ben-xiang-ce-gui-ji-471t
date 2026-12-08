-- A frame retry must read back its original candidate sheet instead of creating one.
CREATE UNIQUE INDEX one_match_sheet_per_negative ON match_sheets(sleeve, frame);

-- Supports the idempotent re-enqueue lookup (kind + payload, failed jobs excluded).
CREATE INDEX jobs_dedup_lookup ON jobs(kind, payload) WHERE status <> 'failed';

-- Original order entry point: one 300-frame review per sleeve, replayed on retry.
CREATE TABLE match_reviews (
    id bigint PRIMARY KEY GENERATED ALWAYS AS IDENTITY,
    sleeve text NOT NULL UNIQUE REFERENCES film_sleeves(sleeve),
    accession text NOT NULL,
    frame_count integer NOT NULL CHECK (frame_count = 300),
    evidence jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
