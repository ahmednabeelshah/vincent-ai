DO $test$
DECLARE n integer;
BEGIN
 EXECUTE 'SET LOCAL ROLE vincent_lab_writer';
 BEGIN
   PERFORM 1 FROM vincent_custody_lab.fixture_generation;
   RAISE EXCEPTION 'unexpected writer read';
 EXCEPTION WHEN insufficient_privilege THEN NULL; END;
 BEGIN
   UPDATE vincent_custody_lab.fixture_root SET revision=revision WHERE slot=1;
   RAISE EXCEPTION 'unexpected writer direct update';
 EXCEPTION WHEN insufficient_privilege THEN NULL; END;
 BEGIN
   PERFORM vincent_custody_lab.publish_fixture(2,2,'fixture-b',NULL,'fixture-nonce-extra',NULL,NULL);
   RAISE EXCEPTION 'unexpected bypass';
 EXCEPTION WHEN insufficient_privilege THEN NULL; END;
 BEGIN
   PERFORM vincent_custody_lab.attempt_expired_fixture_write();
   RAISE EXCEPTION 'unexpected expired lease acceptance';
 EXCEPTION WHEN raise_exception THEN IF SQLERRM <> 'FIXTURE_LEASE_EXPIRED' THEN RAISE; END IF; END;
 EXECUTE 'RESET ROLE';
 EXECUTE 'SET LOCAL ROLE vincent_lab_evaluator';
 SELECT count(*) INTO n FROM vincent_custody_lab.fixture_generation WHERE digest=sha256(payload);
 IF n<>2 THEN RAISE EXCEPTION 'evaluator recovery failed'; END IF;
 BEGIN
   PERFORM vincent_custody_lab.attempt_expired_fixture_write();
   RAISE EXCEPTION 'unexpected evaluator execution';
 EXCEPTION WHEN insufficient_privilege THEN NULL; END;
 BEGIN
   UPDATE vincent_custody_lab.fixture_root SET revision=revision WHERE slot=1;
   RAISE EXCEPTION 'unexpected evaluator write';
 EXCEPTION WHEN insufficient_privilege THEN NULL; END;
 EXECUTE 'RESET ROLE';
EXCEPTION WHEN OTHERS THEN EXECUTE 'RESET ROLE'; RAISE;
END $test$;
SELECT '7 role-switched fixture assertions passed' AS result;
