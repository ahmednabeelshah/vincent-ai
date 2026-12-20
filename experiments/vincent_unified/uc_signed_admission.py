"""Provider-signed custody contract (not a deployed provider authority).

The external protected coordinator must issue a fresh Ed25519 signature over
each admitted lease. Its public key and fingerprint must be pinned by protected
runtime configuration, NOT supplied by a training task or public repository.
No signing key, credentials, grants, or registry seeding are implemented here.
"""
import hashlib
import json
import re
import time

from .uc_candidate_storage import DeltaRootRegistry, TABLE, VOLUME
from .remote_candidate_journal import require

FIELDS = frozenset(("schema","purpose","campaign","parent","commit","review_digest",
                    "job_id","run_id","fence","capacity_bytes","issued_at","expires_at",
                    "table","volume","free_compute","private_acl_verified",
                    "free_capacity_verified","capacity_reserved","registered_run",
                    "exclusive_writer"))
ATTESTATIONS = ("free_compute","private_acl_verified","free_capacity_verified",
                "capacity_reserved","registered_run","exclusive_writer")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
RUN = re.compile(r"[1-9][0-9]*\Z")

def canonical_claim(claim):
    return json.dumps(claim,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")

class ProviderAdmission:
    """Fetch a fresh independently signed provider receipt before every guard."""
    def __init__(self, *, fetch_signed, public_key, trusted_fingerprint, expected, clock=time.time):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        require(callable(fetch_signed) and callable(clock),"PROTECTED_AUTHORITY_REQUIRED")
        require(type(public_key) is bytes and len(public_key)==32
                and hashlib.sha256(public_key).hexdigest()==trusted_fingerprint,
                "TRUSTED_PROVIDER_KEY_REQUIRED")
        self._key=Ed25519PublicKey.from_public_bytes(public_key)
        self._fetch=fetch_signed
        self._clock=clock
        self._expected=dict(expected)
        require(set(self._expected)=={"purpose","campaign","parent","commit","review_digest",
                                     "job_id","run_id","fence","capacity_bytes"},
                "PINNED_LEASE_IDENTITY_REQUIRED")

    def check(self):
        from cryptography.exceptions import InvalidSignature
        try:
            envelope=self._fetch()
            require(isinstance(envelope,dict) and set(envelope)=={"claim","signature"},"INVALID_ADMISSION_ENVELOPE")
            claim=envelope["claim"]
            require(isinstance(claim,dict) and set(claim)==FIELDS,"INVALID_ADMISSION_CLAIMS")
            signature=envelope["signature"]
            require(type(signature) is bytes and len(signature)==64,"INVALID_ADMISSION_SIGNATURE")
            self._key.verify(signature,canonical_claim(claim))
            require(claim["schema"]=="vincent-provider-custody-v1" and claim["purpose"] in ("fixture","native"),
                    "INVALID_ADMISSION_SCHEMA")
            require(claim["table"]==TABLE and claim["volume"]==str(VOLUME),"WRONG_STORAGE_SCOPE")
            require(all(claim[k] is True for k in ATTESTATIONS),"UNVERIFIED_PROVIDER_CUSTODY")
            require(all(type(claim[k]) is str and HEX64.fullmatch(claim[k]) for k in ("campaign","parent","review_digest"))
                and type(claim["commit"]) is str and HEX40.fullmatch(claim["commit"]),"INVALID_SOURCE_IDENTITY")
            require(type(claim["run_id"]) is str and RUN.fullmatch(claim["run_id"])
                and all(type(claim[k]) is int and claim[k]>0 for k in ("job_id","fence","capacity_bytes")),
                "INVALID_PROVIDER_LEASE")
            require(all(type(claim[k]) is int for k in ("issued_at","expires_at"))
                and claim["issued_at"]<=self._clock()<claim["expires_at"],"EXPIRED_OR_FUTURE_LEASE")
            require(all(type(claim[k]) is type(v) and claim[k]==v for k,v in self._expected.items()),
                    "LEASE_IDENTITY_MISMATCH")
            return True
        except (InvalidSignature,ValueError,TypeError,KeyError,OverflowError):
            return False

class SignedDeltaRootRegistry(DeltaRootRegistry):
    """Worker guard plus independent signed provider lease and capacity ceiling.

    SQL still checks server-time expiry, run, fence, revision, expected root,
    and ticket atomically. Provider revocation must advance/expire the row.
    """
    def __init__(self, spark, *, admission, campaign, run_id, fence, capacity_bytes):
        require(isinstance(admission,ProviderAdmission) and admission.check(),"PROVIDER_ADMISSION_REQUIRED")
        expected=admission._expected
        require((expected["campaign"],expected["run_id"],expected["fence"],expected["capacity_bytes"])
                ==(campaign,run_id,fence,capacity_bytes),"REGISTRY_IDENTITY_MISMATCH")
        self._capacity_ceiling=capacity_bytes
        super().__init__(spark,campaign=campaign,run_id=run_id,fence=fence,verify_admission=admission.check)
    def _row(self):
        row=super()._row()
        require(row["remaining_bytes"]<=self._capacity_ceiling,"REGISTRY_EXCEEDS_SIGNED_CAPACITY")
        return row
