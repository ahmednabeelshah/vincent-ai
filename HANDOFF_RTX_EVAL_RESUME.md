# RTX evaluation-only continuation
Step 900 manifest 57d87b32fb7504cdc783a912a5688b0b3114356d0d021b02a7e268d16d06f4e4; original workspace root required for frozen-test lock. All three LR candidates complete. Existing 480 candidate and 246 base replies retained; no loss rows. Notebook SHA256 e9ee9c81f86f7f17e89ce6928ad1a9dfdbbd50f033a1be00282397059030f35c. Resident FP32 and optional batch2 only after both-arm validation exact text, loss <=1e-4 and measured speed. No training, new GPU submission, or production merge by assistant. CPU tests are not live GPU parity. Existing scalar prefix is hashed and new mode locked. NumPy comparison; Numba/PyArrow not added for tiny evaluation data. Dependency lock remains unresolved. Owner submits with free-compute confirmation and shares run ID.

## Administrator preflight for the current storage repair

The current notebook in commit `8bcfa2b244b3dd0064a26652195f6136c85f29e6` has SHA-256 `5f6757e7bf101a6d10ab9bd499c87f7f9b809739914528367a5cb2b71f28185e`. The earlier notebook digest above is superseded. Five CPU storage/recovery tests passed. The live connector continues to reject preparation and readback of parent `118065602215957`. The current grant accepts readiness and train only. Do not put evaluation into the train grant.

With the existing secondary Databricks admin profile, run this read-only check:

```bash
databricks jobs get-run 118065602215957 -p SECONDARY --output json
````

Confirm the parent and evaluation task are terminal and identify the original exact CKPT_DEST, run-as identity, and frozen evaluation location from the original run configuration. Use the actual volume location with `databricks fs ls "dbfs:${CKPT_DEST}/quality_gate" -p SECONDARY`. Verify the committed step-900 manifest and adapter hashes, frozen-test lock bindings, and exact candidate/base row counts. Check the dedicated MCP runner's effective rights to these exact files. Separately verify that the secondary workspace has zero-cost single-RTX coverage for the entire proposed timeout using the account's actual entitlement and remaining balance; an enabled Worker flag or an earlier RTX run is insufficient.

A real MCP registration needs a dedicated evaluation-only grant and fixed task payload covering the original terminal parent, approved runner, exact notebook digest and Git commit, checkpoint destination and selected manifest hash, frozen lock and preserved-row receipts, RTX6000 only, bounded timeout, no fallback/retries, and durable single-run registration. No supported environment binding exists for such a plan in the currently live Worker. Neither registration nor deployment has occurred. No GPU submission, training, or changes to checkpoint data.
