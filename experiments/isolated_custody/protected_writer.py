"""Protected writer-only integration; unprovisioned, no training dispatch.

Delta remains sole root CAS authority. Cloudflare inspect only proves current
lease at an instant; independently administered revocation must invalidate the
Delta row before replacement writer receives a lease. Never deploy this mere
client check as a substitute for UC ACLs or provider-side run termination.
"""
import hashlib
import secrets
import time
from .verify_live import canonical, verify_live
from .capacity_evidence import verify_detailed_evidence
from experiments.vincent_unified.uc_candidate_storage import DeltaRootRegistry
from experiments.vincent_unified.uc_signed_admission import ProviderAdmission
from experiments.vincent_unified.remote_candidate_journal import require

class EvidenceBoundRegistry(DeltaRootRegistry):
    def __init__(self, spark, *, certificate, root_pin, expected, expected_writer,
                 expected_runner, evidence_pin, fetch_provider, fetch_evidence,
                 fetch_inspect, clock=time.time):
        require(all(callable(fn) for fn in (fetch_provider, fetch_evidence, fetch_inspect, clock)),
                "PROTECTED_TRANSPORT_REQUIRED")
        self.certificate = certificate
        self.root_pin = root_pin
        self.expected = dict(expected)
        self.writer = expected_writer
        self.runner = expected_runner
        self.evidence_pin = evidence_pin
        self.fetch_provider = fetch_provider
        self.fetch_evidence = fetch_evidence
        self.fetch_inspect = fetch_inspect
        self.clock = clock
        require(self.expected.get("purpose") == "native", "NATIVE_ONLY")
        self.ceiling = self.expected["capacity_bytes"]
        super().__init__(spark, campaign=self.expected["campaign"], run_id=self.expected["run_id"],
                         fence=self.expected["fence"], verify_admission=self._verify)
        self._guard()

    def _verify(self):
        now = int(self.clock())
        # current_user() is queried from the storage session, not a task flag.
        identities = self._query("SELECT current_user() AS principal")
        require(len(identities) == 1 and identities[0].get("principal") == self.writer,
                "PROTECTED_WRITER_REQUIRED")
        signed = self.fetch_provider()
        provider_key = bytes.fromhex(self.certificate["keys"]["provider"])
        # Root verification and the separately pinned evidence digest are
        # mandatory in verify_detailed_evidence below.
        admission = ProviderAdmission(fetch_signed=lambda: signed, public_key=provider_key,
                    trusted_fingerprint=hashlib.sha256(provider_key).hexdigest(),
                    expected=self.expected, clock=self.clock)
        require(admission.check(), "PROVIDER_ADMISSION_REQUIRED")
        claim = signed["claim"]
        detailed = verify_detailed_evidence(self.fetch_evidence(), self.certificate,
                    self.root_pin, claim, expected_writer=self.writer,
                    expected_runner=self.runner, actual_principal=identities[0]["principal"],
                    expected_evidence_sha256=self.evidence_pin, now=now)
        unsigned = {k:v for k,v in self.certificate.items() if k != "signature"}
        authority_id = hashlib.sha256(b"vincent-custody-authority-v1\0"+canonical(unsigned)).hexdigest()
        expires = min(now+10, claim["expires_at"], detailed["expires_at"], self.certificate["expires_at"])
        require(expires > now, "INSPECTION_EXPIRED")
        challenge = {"schema":"vincent-fence-request-v1","namespace":"native-v9b","action":"inspect",
                     "authority_id":authority_id,"nonce":secrets.token_hex(32),"issued_at":now,
                     "expires_at":expires,"run":self.run_id,"fence":self.fence}
        receipt = self.fetch_inspect(challenge)
        verify_live(receipt, self.certificate,self.root_pin,challenge,claim,
                    signed["signature"].hex(),claim,now=int(self.clock()))
        return True

    def _update(self, row, clause, extra):
        self._guard()
        return super()._update(row, clause, extra)

    def _row(self):
        row = super()._row()
        require(row["remaining_bytes"] <= self.ceiling, "REGISTRY_EXCEEDS_SIGNED_CAPACITY")
        return row
