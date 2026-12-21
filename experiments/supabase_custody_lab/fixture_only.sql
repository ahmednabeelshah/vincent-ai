-- Isolated synthetic fixture only. Never run against production or an existing project.
CREATE SCHEMA vincent_custody_lab;
REVOKE ALL ON SCHEMA vincent_custody_lab FROM PUBLIC, anon, authenticated, service_role;
ALTER DEFAULT PRIVILEGES IN SCHEMA vincent_custody_lab REVOKE ALL ON TABLES FROM PUBLIC, anon, authenticated, service_role;
ALTER DEFAULT PRIVILEGES IN SCHEMA vincent_custody_lab REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC, anon, authenticated, service_role;
CREATE TABLE vincent_custody_lab.fixture_root (
  slot integer PRIMARY KEY CHECK (slot = 1),
  revision integer NOT NULL CHECK (revision BETWEEN 0 AND 2),
  fence integer NOT NULL CHECK (fence BETWEEN 1 AND 2),
  fixture_writer text NOT NULL CHECK (fixture_writer IN ('fixture-a','fixture-b')),
  expires_at timestamptz NOT NULL,
  root_sha bytea CHECK (root_sha IS NULL OR octet_length(root_sha) = 32),
  used_bytes integer NOT NULL CHECK (used_bytes BETWEEN 0 AND 262144),
  CHECK ((revision = 0) = (root_sha IS NULL)),
  CHECK (used_bytes = revision * 131072)
);
CREATE TABLE vincent_custody_lab.fixture_generation (
  revision integer PRIMARY KEY CHECK (revision BETWEEN 1 AND 2),
  nonce text UNIQUE NOT NULL CHECK (nonce IN ('fixture-nonce-a','fixture-nonce-b')),
  parent_sha bytea CHECK (parent_sha IS NULL OR octet_length(parent_sha) = 32),
  digest bytea UNIQUE NOT NULL CHECK (octet_length(digest)=32),
  payload bytea NOT NULL CHECK (
    octet_length(payload)=131072 AND
    payload = convert_to(repeat(CASE revision WHEN 1 THEN 'A' ELSE 'B' END,131072),'UTF8')
  ),
  CHECK (digest = sha256(payload))
);
CREATE TABLE vincent_custody_lab.fixture_receipt (
  name text PRIMARY KEY, passed boolean NOT NULL CHECK (passed)
);
ALTER TABLE vincent_custody_lab.fixture_root ENABLE ROW LEVEL SECURITY;
ALTER TABLE vincent_custody_lab.fixture_root FORCE ROW LEVEL SECURITY;
ALTER TABLE vincent_custody_lab.fixture_generation ENABLE ROW LEVEL SECURITY;
ALTER TABLE vincent_custody_lab.fixture_generation FORCE ROW LEVEL SECURITY;
ALTER TABLE vincent_custody_lab.fixture_receipt ENABLE ROW LEVEL SECURITY;
ALTER TABLE vincent_custody_lab.fixture_receipt FORCE ROW LEVEL SECURITY;
REVOKE ALL ON ALL TABLES IN SCHEMA vincent_custody_lab FROM PUBLIC, anon, authenticated, service_role;

-- Admin-only fixture, not a production API, signing service or live workload identity.
-- All checks and bytes/root updates are one DB transaction; row lock serializes callers.
CREATE FUNCTION vincent_custody_lab.publish_fixture(
  expected_revision integer, expected_fence integer, claimed_writer text,
  expected_root bytea, nonce_value text, payload_value bytea, expected_digest bytea
) RETURNS bytea
LANGUAGE plpgsql SECURITY INVOKER SET search_path = pg_catalog
AS $fn$
DECLARE s vincent_custody_lab.fixture_root%ROWTYPE;
DECLARE got bytea;
BEGIN
  SELECT * INTO STRICT s FROM vincent_custody_lab.fixture_root WHERE slot=1 FOR UPDATE;
  IF s.expires_at <= clock_timestamp() THEN RAISE EXCEPTION 'FIXTURE_LEASE_EXPIRED'; END IF;
  IF s.fence IS DISTINCT FROM expected_fence OR s.fixture_writer IS DISTINCT FROM claimed_writer
    THEN RAISE EXCEPTION 'FIXTURE_STALE_OR_WRONG_WRITER'; END IF;
  IF s.revision IS DISTINCT FROM expected_revision OR s.root_sha IS DISTINCT FROM expected_root
    THEN RAISE EXCEPTION 'FIXTURE_STALE_ROOT'; END IF;
  IF EXISTS (SELECT 1 FROM vincent_custody_lab.fixture_generation WHERE nonce=nonce_value)
    THEN RAISE EXCEPTION 'FIXTURE_REPLAY'; END IF;
  IF payload_value IS NULL OR octet_length(payload_value) <> 131072
    THEN RAISE EXCEPTION 'FIXTURE_SIZE'; END IF;
  IF s.used_bytes + octet_length(payload_value) > 262144
    THEN RAISE EXCEPTION 'FIXTURE_BUDGET'; END IF;
  got := sha256(payload_value);
  IF got IS DISTINCT FROM expected_digest THEN RAISE EXCEPTION 'FIXTURE_HASH'; END IF;
  INSERT INTO vincent_custody_lab.fixture_generation(revision,nonce,parent_sha,digest,payload)
    VALUES(s.revision+1,nonce_value,s.root_sha,got,payload_value);
  UPDATE vincent_custody_lab.fixture_root
    SET revision=s.revision+1, root_sha=got, used_bytes=s.used_bytes+octet_length(payload_value)
    WHERE slot=1 AND revision=s.revision AND fence=s.fence;
  IF NOT FOUND THEN RAISE EXCEPTION 'FIXTURE_CAS'; END IF;
  RETURN got;
END
$fn$;
REVOKE ALL ON FUNCTION vincent_custody_lab.publish_fixture(integer,integer,text,bytea,text,bytea,bytea)
 FROM PUBLIC, anon, authenticated, service_role;

-- Only two exact 128 KiB public synthetic fixtures can be stored in this lab.
DO $test$
DECLARE a bytea := convert_to(repeat('A',131072),'UTF8');
DECLARE b bytea := convert_to(repeat('B',131072),'UTF8');
DECLARE ha bytea := sha256(a);
DECLARE hb bytea := sha256(b);
BEGIN
  INSERT INTO vincent_custody_lab.fixture_root VALUES(1,0,1,'fixture-a',clock_timestamp()+interval '5 minutes',NULL,0);
  BEGIN
    PERFORM vincent_custody_lab.publish_fixture(0,1,'bad-writer',NULL,'fixture-nonce-a',a,ha);
    RAISE EXCEPTION 'UNEXPECTED_ACCEPT';
  EXCEPTION WHEN raise_exception THEN IF SQLERRM <> 'FIXTURE_STALE_OR_WRONG_WRITER' THEN RAISE; END IF; END;
  INSERT INTO vincent_custody_lab.fixture_receipt VALUES ('wrong_writer_label_denied',true);
  BEGIN
    PERFORM vincent_custody_lab.publish_fixture(0,1,'fixture-a',NULL,'fixture-nonce-a',a,hb);
    RAISE EXCEPTION 'UNEXPECTED_ACCEPT';
  EXCEPTION WHEN raise_exception THEN IF SQLERRM <> 'FIXTURE_HASH' THEN RAISE; END IF; END;
  INSERT INTO vincent_custody_lab.fixture_receipt VALUES ('bad_hash_denied',true);
  IF vincent_custody_lab.publish_fixture(0,1,'fixture-a',NULL,'fixture-nonce-a',a,ha) <> ha THEN RAISE EXCEPTION 'BAD_COMMIT'; END IF;
  INSERT INTO vincent_custody_lab.fixture_receipt VALUES ('first_fixture_committed',true);
  BEGIN
    PERFORM vincent_custody_lab.publish_fixture(1,1,'fixture-a',ha,'fixture-nonce-a',b,hb);
    RAISE EXCEPTION 'UNEXPECTED_ACCEPT';
  EXCEPTION WHEN raise_exception THEN IF SQLERRM <> 'FIXTURE_REPLAY' THEN RAISE; END IF; END;
  INSERT INTO vincent_custody_lab.fixture_receipt VALUES ('nonce_replay_denied',true);
  UPDATE vincent_custody_lab.fixture_root SET fence=2,fixture_writer='fixture-b' WHERE slot=1;
  BEGIN
    PERFORM vincent_custody_lab.publish_fixture(1,1,'fixture-a',ha,'fixture-nonce-b',b,hb);
    RAISE EXCEPTION 'UNEXPECTED_ACCEPT';
  EXCEPTION WHEN raise_exception THEN IF SQLERRM <> 'FIXTURE_STALE_OR_WRONG_WRITER' THEN RAISE; END IF; END;
  INSERT INTO vincent_custody_lab.fixture_receipt VALUES ('stale_fence_denied',true);
  BEGIN
    PERFORM vincent_custody_lab.publish_fixture(0,2,'fixture-b',NULL,'fixture-nonce-b',b,hb);
    RAISE EXCEPTION 'UNEXPECTED_ACCEPT';
  EXCEPTION WHEN raise_exception THEN IF SQLERRM <> 'FIXTURE_STALE_ROOT' THEN RAISE; END IF; END;
  INSERT INTO vincent_custody_lab.fixture_receipt VALUES ('stale_root_denied',true);
  IF vincent_custody_lab.publish_fixture(1,2,'fixture-b',ha,'fixture-nonce-b',b,hb) <> hb THEN RAISE EXCEPTION 'BAD_COMMIT'; END IF;
  INSERT INTO vincent_custody_lab.fixture_receipt VALUES ('second_fixture_committed',true);
  BEGIN
    PERFORM vincent_custody_lab.publish_fixture(2,2,'fixture-b',hb,'fixture-nonce-extra',b,hb);
    RAISE EXCEPTION 'UNEXPECTED_ACCEPT';
  EXCEPTION WHEN raise_exception THEN IF SQLERRM <> 'FIXTURE_BUDGET' THEN RAISE; END IF; END;
  INSERT INTO vincent_custody_lab.fixture_receipt VALUES ('byte_budget_denied',true);
  UPDATE vincent_custody_lab.fixture_root SET expires_at=clock_timestamp()-interval '1 second' WHERE slot=1;
  BEGIN
    PERFORM vincent_custody_lab.publish_fixture(2,2,'fixture-b',hb,'fixture-nonce-extra',b,hb);
    RAISE EXCEPTION 'UNEXPECTED_ACCEPT';
  EXCEPTION WHEN raise_exception THEN IF SQLERRM <> 'FIXTURE_LEASE_EXPIRED' THEN RAISE; END IF; END;
  INSERT INTO vincent_custody_lab.fixture_receipt VALUES ('expired_lease_denied',true);
  IF (SELECT count(*) FROM vincent_custody_lab.fixture_generation) <> 2 THEN RAISE EXCEPTION 'PARTIAL_WRITE'; END IF;
END
$test$;
-- Final fixture lease is deliberately expired. No active writer, no live model payload.
