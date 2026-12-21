-- Role separation test against the existing sealed synthetic fixture only.
-- No LOGIN role, password, API key, trained model bytes, or active lease.
CREATE ROLE vincent_lab_function_owner NOLOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
CREATE ROLE vincent_lab_writer NOLOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
CREATE ROLE vincent_lab_evaluator NOLOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
-- Only existing project administrator may assume these roles for this test.
GRANT vincent_lab_function_owner, vincent_lab_writer, vincent_lab_evaluator TO postgres WITH SET TRUE, INHERIT FALSE;
GRANT USAGE ON SCHEMA vincent_custody_lab TO vincent_lab_function_owner, vincent_lab_writer, vincent_lab_evaluator;
GRANT SELECT,UPDATE ON vincent_custody_lab.fixture_root TO vincent_lab_function_owner;
GRANT SELECT,INSERT ON vincent_custody_lab.fixture_generation TO vincent_lab_function_owner;
GRANT SELECT ON vincent_custody_lab.fixture_root, vincent_custody_lab.fixture_generation TO vincent_lab_evaluator;
GRANT EXECUTE ON FUNCTION vincent_custody_lab.publish_fixture(integer,integer,text,bytea,text,bytea,bytea) TO vincent_lab_function_owner;
CREATE POLICY fixture_owner_root_read ON vincent_custody_lab.fixture_root FOR SELECT TO vincent_lab_function_owner USING (true);
CREATE POLICY fixture_owner_root_update ON vincent_custody_lab.fixture_root FOR UPDATE TO vincent_lab_function_owner USING (true) WITH CHECK (slot=1);
CREATE POLICY fixture_owner_generation_read ON vincent_custody_lab.fixture_generation FOR SELECT TO vincent_lab_function_owner USING (true);
CREATE POLICY fixture_owner_generation_insert ON vincent_custody_lab.fixture_generation FOR INSERT TO vincent_lab_function_owner WITH CHECK (true);
CREATE POLICY fixture_evaluator_root_read ON vincent_custody_lab.fixture_root FOR SELECT TO vincent_lab_evaluator USING (true);
CREATE POLICY fixture_evaluator_generation_read ON vincent_custody_lab.fixture_generation FOR SELECT TO vincent_lab_evaluator USING (true);

-- No caller-controlled bytes, nonce, writer label, lease or root.
-- Role check is deliberate lab-only SET ROLE; this is not external authentication.
CREATE FUNCTION vincent_custody_lab.attempt_expired_fixture_write()
RETURNS bytea LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog
AS $fn$
DECLARE current_root bytea;
BEGIN
  IF current_setting('role',true) IS DISTINCT FROM 'vincent_lab_writer'
    THEN RAISE EXCEPTION 'LAB_ROLE_REQUIRED'; END IF;
  SELECT root_sha INTO STRICT current_root FROM vincent_custody_lab.fixture_root WHERE slot=1;
  RETURN vincent_custody_lab.publish_fixture(2,2,'fixture-b',current_root,
    'fixture-nonce-extra',convert_to(repeat('B',131072),'UTF8'),
    sha256(convert_to(repeat('B',131072),'UTF8')));
END
$fn$;
REVOKE ALL ON FUNCTION vincent_custody_lab.attempt_expired_fixture_write() FROM PUBLIC, anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION vincent_custody_lab.attempt_expired_fixture_write() TO vincent_lab_writer;
GRANT CREATE ON SCHEMA vincent_custody_lab TO vincent_lab_function_owner;
ALTER FUNCTION vincent_custody_lab.attempt_expired_fixture_write() OWNER TO vincent_lab_function_owner;
REVOKE CREATE ON SCHEMA vincent_custody_lab FROM vincent_lab_function_owner;
-- Final fixture data remains intact. Separate role-switched verification follows.
