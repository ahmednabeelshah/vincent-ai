"""Synthetic cross-runtime verification invoked by the workerd test."""
import copy
import json
import sys
from cryptography.exceptions import InvalidSignature
from verify_live import verify_live

args=json.load(sys.stdin)
def check(**changes):
    return verify_live(**(args|changes))

assert check()["fence"] == 1
assert check()["run"] == "501"
for changes in (
    {"pinned_root":"0"*64},
    {"expected_request":args["expected_request"]|{"nonce":"0"*64}},
    {"now":args["now"]+11},
    {"provider_signature":"0"*128},
    {"provider_claim":args["provider_claim"]|{"capacity_bytes":1}},
):
    try:
        check(**changes)
    except (ValueError,InvalidSignature):
        continue
    raise AssertionError("tampered or stale input was accepted")
bad=copy.deepcopy(args["result"])
bad["receipt"]["state"]["fence"]=2
try:
    check(result=bad)
except (ValueError,InvalidSignature):
    pass
else:
    raise AssertionError("tampered receipt was accepted")
print("Python verified actual workerd receipt, provider claim and bounded freshness; rejected six negatives")
