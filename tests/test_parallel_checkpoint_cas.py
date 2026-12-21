"""Multiprocess public fixture tests; no model, provider or credentials."""
import multiprocessing as mp
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from experiments.parallel_checkpoint.registry import (
    Conflict, FixtureRegistry, Head, MAX_FIXTURE_BYTES, sha,
)

PARENT = b"public immutable parent weights fixture"
RECEIPT = sha(b"public evaluator and owner approval fixture")


def approved(operation, expected, target, receipt):
    return receipt == RECEIPT


def worker(path, candidate, base, barrier, queue):
    try:
        store = FixtureRegistry(path)
        lease = store.start(candidate, sha(candidate.encode()), candidate+"-run", base)
        # Both leases must coexist before either worker may publish.
        barrier.wait(timeout=15)
        root = store.publish(lease, None, candidate.encode()*128)
        barrier.wait(timeout=15)
        queue.put((candidate, root, store.parent()[0]))
    except BaseException as exc:
        queue.put(("ERROR", repr(exc), ""))


def publish_worker(path, lease, expected, payload, barrier, queue):
    try:
        store = FixtureRegistry(path)
        barrier.wait(timeout=15)
        root = store.publish(lease, expected, payload)
        queue.put(("WIN", root, payload))
    except Conflict as exc:
        queue.put(("LOSE", str(exc), payload))
    except BaseException as exc:
        queue.put(("ERROR", repr(exc), payload))


def promotion_worker(path, candidate, root, expected, barrier, queue):
    try:
        store = FixtureRegistry(path)
        barrier.wait(timeout=15)
        head = store.promote(candidate, root, expected, receipt=RECEIPT, authorize=approved)
        queue.put(("WIN", candidate, head))
    except Conflict as exc:
        queue.put(("LOSE", candidate, str(exc)))
    except BaseException as exc:
        queue.put(("ERROR", candidate, repr(exc)))


def crash_worker(path, lease, expected, committed):
    store = FixtureRegistry(path)
    if committed:
        store.publish(lease, expected, b"committed before reply")
        os._exit(73)
    # Simulate termination after mutations but before COMMIT.
    with store._transaction() as db:
        db.execute("UPDATE candidate SET root='uncommitted',seq=999 WHERE id=?",
                   (lease.candidate,))
        os._exit(74)


class ParallelCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name)/"fixture.sqlite")
        self.store = FixtureRegistry(self.path, PARENT)
        self.base = self.store.head()
        self.ctx = mp.get_context("spawn")

    def start(self, cid="A", run="runA", ttl=60):
        return self.store.start(cid, sha(cid.encode()), run, self.base, ttl=ttl)

    def race(self, target, args):
        barrier = self.ctx.Barrier(len(args))
        queue = self.ctx.Queue()
        processes = [self.ctx.Process(target=target, args=(self.path,*a,barrier,queue))
                     for a in args]
        try:
            for p in processes:
                p.start()
            results = [queue.get(timeout=25) for _ in processes]
            for p in processes:
                p.join(timeout=10)
                self.assertEqual(p.exitcode, 0)
            self.assertNotIn("ERROR", [r[0] for r in results], results)
            return results
        finally:
            for p in processes:
                if p.is_alive():
                    p.terminate()
                    p.join()
            queue.close()
            queue.join_thread()

    def test_two_processes_hold_leases_and_publish(self):
        results = self.race(worker, [("A",self.base),("B",self.base)])
        self.assertEqual({x[0] for x in results},{"A","B"})
        self.assertNotEqual(results[0][1],results[1][1])
        for candidate,root,parent in results:
            self.assertEqual(parent,sha(PARENT))
            self.assertEqual(self.store.recover(candidate),(root,candidate.encode()*128))
        self.assertEqual(self.store.head(),self.base)

    def test_competing_promotions_one_wins_both_checkpoints_survive(self):
        a,b=self.start(),self.start("B","runB")
        ra=self.store.publish(a,None,b"candidate A")
        rb=self.store.publish(b,None,b"candidate B")
        results=self.race(promotion_worker,[("A",ra,self.base),("B",rb,self.base)])
        self.assertEqual(sorted(x[0] for x in results),["LOSE","WIN"])
        win=next(x for x in results if x[0]=="WIN")
        lose=next(x for x in results if x[0]=="LOSE")
        self.assertEqual(lose[2],"STALE_PROMOTION_HEAD")
        self.assertEqual(self.store.head(),win[2])
        self.assertEqual(self.store.restore(ra),b"candidate A")
        self.assertEqual(self.store.restore(rb),b"candidate B")
        self.assertEqual(self.store.parent(),(sha(PARENT),PARENT))

    def test_same_candidate_simultaneous_writes_one_wins(self):
        a=self.start()
        results=self.race(publish_worker,[(a,None,b"first"),(a,None,b"second")])
        self.assertEqual(sorted(x[0] for x in results),["LOSE","WIN"])
        winner=next(x for x in results if x[0]=="WIN")
        loser=next(x for x in results if x[0]=="LOSE")
        self.assertEqual(loser[1],"STALE_CANDIDATE_ROOT")
        self.assertEqual(self.store.recover("A"),(winner[1],winner[2]))

    def test_same_candidate_stale_root_and_cross_candidate_lease(self):
        a,b=self.start(),self.start("B","runB")
        r=self.store.publish(a,None,b"one")
        from experiments.parallel_checkpoint.registry import Lease
        with self.assertRaisesRegex(Conflict,"STALE_CANDIDATE_LEASE"):
            self.store.publish(Lease("A",b.run,b.fence),r,b"foreign write")
        with self.assertRaisesRegex(Conflict,"STALE_CANDIDATE_ROOT"):
            self.store.publish(a,None,b"stale write")
        r2=self.store.publish(a,r,b"two")
        self.assertEqual(self.store.restore(r),b"one")
        self.assertEqual(self.store.recover("A"),(r2,b"two"))
        self.assertEqual(self.store.recover("B"),(None,PARENT))

    def test_duplicate_job_and_fence_recovery(self):
        a=self.start()
        with self.assertRaisesRegex(Conflict,"DUPLICATE"):
            self.store.start("other",sha(b"A"),"other",self.base)
        with self.assertRaisesRegex(Conflict,"CANDIDATE_ALREADY_LEASED"):
            self.store.reclaim("A","newrun")
        r=self.store.publish(a,None,b"old")
        self.store.release(a)
        b=self.store.reclaim("A","newrun")
        self.assertEqual(b.fence,a.fence+1)
        with self.assertRaisesRegex(Conflict,"STALE_CANDIDATE_LEASE"):
            self.store.publish(a,r,b"stale")
        self.store.renew(b)
        r2=self.store.publish(b,r,b"resumed")
        self.assertEqual(self.store.recover("A"),(r2,b"resumed"))

    def test_expiry_is_candidate_scoped(self):
        a=self.start(ttl=0.001)
        b=self.start("B","runB")
        # Ensure deadline has passed without affecting B.
        import time
        time.sleep(0.02)
        with self.assertRaisesRegex(Conflict,"STALE_CANDIDATE_LEASE"):
            self.store.publish(a,None,b"expired")
        self.store.publish(b,None,b"unaffected")
        self.assertEqual(self.store.reclaim("A","recovery").fence,2)

    def test_crash_before_commit_and_lost_reply_after_commit(self):
        a=self.start()
        old=self.store.publish(a,None,b"initial")
        for committed,code in [(False,74),(True,73)]:
            p=self.ctx.Process(target=crash_worker,args=(self.path,a,old,committed))
            p.start()
            p.join(timeout=15)
            if p.is_alive():
                p.terminate(); p.join()
            self.assertEqual(p.exitcode,code)
            recovered=FixtureRegistry(self.path).recover("A")
            if not committed:
                self.assertEqual(recovered,(old,b"initial"))
            else:
                self.assertNotEqual(recovered[0],old)
                self.assertEqual(recovered[1],b"committed before reply")
                with self.assertRaisesRegex(Conflict,"STALE_CANDIDATE_ROOT"):
                    self.store.publish(a,old,b"blind retry")
        self.assertEqual(self.store.restore(old),b"initial")

    def test_approval_bound_to_exact_target_and_head(self):
        a=self.start()
        root=self.store.publish(a,None,b"candidate")
        def authorize(op,expected,target,receipt):
            return (op,expected,target,receipt)==("promote",self.base,root,RECEIPT)
        with self.assertRaisesRegex(Conflict,"FIXTURE_APPROVAL_REQUIRED"):
            self.store.promote("A",root,self.base,receipt=sha(b"wrong"),authorize=authorize)
        new=self.store.publish(a,root,b"changed after evaluation")
        with self.assertRaisesRegex(Conflict,"STALE_CANDIDATE_ROOT"):
            self.store.promote("A",root,self.base,receipt=RECEIPT,authorize=authorize)
        with self.assertRaisesRegex(Conflict,"FIXTURE_APPROVAL_REQUIRED"):
            self.store.promote("A",new,self.base,receipt=RECEIPT,authorize=authorize)
        self.assertEqual(self.store.head(),self.base)

    def test_rollback_no_aba_and_no_stale_sibling_promotion(self):
        a,b=self.start(),self.start("B","runB")
        ra=self.store.publish(a,None,b"a")
        rb=self.store.publish(b,None,b"b")
        h1=self.store.promote("A",ra,self.base,receipt=RECEIPT,authorize=approved)
        h2=self.store.rollback(h1,0,receipt=RECEIPT,authorize=approved)
        self.assertEqual(h2,Head(2,self.base.root))
        with self.assertRaisesRegex(Conflict,"STALE_PROMOTION_HEAD"):
            self.store.promote("B",rb,self.base,receipt=RECEIPT,authorize=approved)
        with self.assertRaisesRegex(Conflict,"CANDIDATE_REQUIRES_REBASE"):
            self.store.promote("B",rb,h2,receipt=RECEIPT,authorize=approved)
        c=self.store.start("C",sha(b"C"),"runC",h2)
        rc=self.store.publish(c,None,b"fresh")
        h3=self.store.promote("C",rc,h2,receipt=RECEIPT,authorize=approved)
        self.assertEqual(h3.generation,3)
        self.assertEqual(self.store.restore(ra),b"a")
        self.assertEqual(self.store.restore(rb),b"b")

    def test_immutable_parent_and_snapshot(self):
        a=self.start()
        root=self.store.publish(a,None,b"data")
        with self.assertRaisesRegex(Conflict,"PARENT_MISMATCH"):
            FixtureRegistry(self.path,b"different")
        with sqlite3.connect(self.path) as db:
            for sql in ("UPDATE parent SET payload=x'00'", "DELETE FROM snapshot",
                        "UPDATE history SET root='other'"):
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute(sql)
        self.assertEqual(self.store.restore(root),b"data")

    def test_corrupt_payload_detected_on_recovery_and_promotion(self):
        a=self.start()
        r=self.store.publish(a,None,b"good")
        # Simulate privileged corruption; ordinary writers cannot do this through API.
        with sqlite3.connect(self.path) as db:
            db.execute("DROP TRIGGER snapshot_no_update")
            db.execute("UPDATE snapshot SET payload=x'00' WHERE root=?",(r,))
        with self.assertRaisesRegex(Conflict,"SNAPSHOT_INTEGRITY"):
            self.store.recover("A")
        with self.assertRaisesRegex(Conflict,"SNAPSHOT_INTEGRITY"):
            self.store.promote("A",r,self.base,receipt=RECEIPT,authorize=approved)
        self.assertEqual(self.store.head(),self.base)

    def test_fixture_budget_and_oversize_rejection(self):
        a=self.start()
        with self.assertRaisesRegex(Conflict,"INVALID_FIXTURE"):
            self.store.publish(a,None,b"x"*(MAX_FIXTURE_BYTES+1))
        root=None
        for _ in range(16):
            root=self.store.publish(a,root,b"x"*MAX_FIXTURE_BYTES)
        with self.assertRaisesRegex(Conflict,"FIXTURE_BUDGET"):
            self.store.publish(a,root,b"x")
        self.assertEqual(self.store.recover("A"),(root,b"x"*MAX_FIXTURE_BYTES))

    def test_new_candidate_can_read_promoted_base(self):
        a=self.start()
        root=self.store.publish(a,None,b"promoted overlay")
        head=self.store.promote("A",root,self.base,receipt=RECEIPT,authorize=approved)
        self.store.start("B",sha(b"B"),"runB",head)
        self.assertEqual(self.store.recover("B"),(None,b"promoted overlay"))
        self.assertEqual(self.store.parent()[1],PARENT)


if __name__=="__main__":
    unittest.main()
