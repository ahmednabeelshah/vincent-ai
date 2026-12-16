# Databricks notebook source
# Vincent standalone v1. Start only after MCP reserves the secondary GPU lease.
# Select Serverless GPU 1xA10 and Databricks AI environment version 6.
# Run All once. Give ChatGPT only the printed public pairing fingerprint.
# Terminate the GPU session when done before confirming release through MCP.
# This notebook executes only the embedded program. No executable input is accepted.

PROGRAM = r"""
from hashlib import sha256
import torch

def run():
    # Compare a nontrivial, exactly representable GPU result with its CPU reference.
    x = torch.arange(128 * 128, dtype=torch.int32).reshape(128, 128).remainder(17).float()
    ref = x @ x.T
    with torch.inference_mode():
        device_x = x.cuda()
        y = device_x @ device_x.T
        torch.cuda.synchronize()
        if not y.is_cuda or not torch.equal(y.cpu(), ref):
            raise RuntimeError("GPU parity failure")
        return sha256(y.cpu().contiguous().numpy().tobytes()).hexdigest()
"""

def interactive_main():
    import hashlib
    import json
    import re
    import secrets
    import threading
    import time
    import requests
    from databricks.sdk import WorkspaceClient
    import torch

    host = WorkspaceClient().config.host.rstrip("/")
    if host != "https://dbc-4f65fcb3-c7e8.cloud.databricks.com":
        raise RuntimeError("Secondary workspace required")
    if torch.cuda.device_count() != 1 or "A10G" not in torch.cuda.get_device_name(0):
        raise RuntimeError("One A10G required")
    # Compatibility evidence only. The UI environment selector remains authoritative.
    if torch.__version__.split("+")[0] != "2.11.0" or torch.version.cuda != "13.0":
        raise RuntimeError("Select the unmodified Databricks AI v6 base environment")
    digest = lambda data: hashlib.sha256(data.encode("utf-8")).hexdigest()
    program_hash = digest(PROGRAM)
    token = secrets.token_hex(32)
    base = "https://vincent-general-mcp.shahnabeel9210.workers.dev/v1/standalone"
    def post(payload):
        try:
            with requests.post(base, json=payload, headers={"Authorization": "Bearer " + token},
                               allow_redirects=False, timeout=(4, 8), stream=True) as response:
                if response.status_code == 401 and payload["action"] == "claim":
                    return None
                if response.status_code != 200:
                    raise ValueError()
                raw = response.raw.read(2049, decode_content=True)
                if len(raw) > 2048:
                    raise ValueError()
                return json.loads(raw)
        except Exception:
            raise RuntimeError("Standalone relay unavailable. Stop and reconcile. Do not restart.") from None
    print("Public pairing fingerprint", digest(token), flush=True)
    deadline = time.monotonic() + 600
    claim = None
    while time.monotonic() < deadline:
        claim = post(dict(action="claim", program_sha256=program_hash, device="A10G", torch="2.11.0", cuda="13.0"))
        if claim is not None:
            break
        time.sleep(15)
    if not claim or claim.get("status") != "CLAIMED" or claim.get("program_sha256") != program_hash:
        raise RuntimeError("No matching authorization. Terminate the session.")
    session = claim.get("session_id")
    if not isinstance(session, str) or not re.fullmatch("[a-f0-9]{32}", session):
        raise RuntimeError("Session mismatch")
    print("Paired session", session, flush=True)
    begin = time.monotonic()
    stopped = threading.Event()
    def heartbeat():
        seq = 0
        while not stopped.wait(40):
            seq += 1
            try:
                post(dict(action="heartbeat", session_id=session, seq=seq))
            except RuntimeError:
                return
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    result = dict(action="finish", session_id=session, outcome="FAILED")
    try:
        scope = {}
        exec(compile(PROGRAM, "<reviewed-local-program>", "exec"), scope)
        value = scope["run"]()
        if time.monotonic() - begin > 900 or not re.fullmatch("[a-f0-9]{64}", value):
            raise RuntimeError("Invalid result or budget exceeded")
        result.update(outcome="COMPLETE", result_sha256=value)
    finally:
        stopped.set()
        thread.join(timeout=15)
        result["elapsed_ms"] = round((time.monotonic() - begin) * 1000)
        reply = post(result)
        if reply.get("status") != result["outcome"]:
            raise RuntimeError("Receipt not confirmed")
        print("Notebook report", result, flush=True)
        print("Terminate this GPU session before confirming release in ChatGPT.", flush=True)

interactive_main()
