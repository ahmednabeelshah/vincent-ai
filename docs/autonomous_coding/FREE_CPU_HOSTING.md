# Free CPU hosting and inference options

## Oracle Cloud Always Free A1

Current official allowance: 1,500 OCPU-hours and 9,000 GB-hours monthly, equivalent to a maximum of 2 OCPUs and 12 GB RAM across A1 Always Free instances. The allocation is in the tenancy home region, with 200 GB total Always Free block storage. Capacity is not guaranteed; Oracle documents out-of-host-capacity conditions. Idle Always Free instances can be reclaimed when, over seven days, the 95th percentile CPU, network and (for A1) memory utilization are each below 20%.

Official references:
- https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm
- https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier.htm

Ollama publishes a native Linux ARM64 package and the installer detects aarch64. This makes the A1 architecture technically compatible with the current Ollama runtime. It does not establish model performance or model compatibility on a specific VM.

Proposed non-paid validation, only after owner provisions an Always Free eligible instance:
1. Verify tenancy shape is explicitly labelled Always Free Eligible before create.
2. Allocate no more than 2 OCPUs, 12 GB RAM and the 200 GB shared block-volume allowance; do not upgrade the account.
3. Verify ARM64, cgroup limits, available memory and disk before downloading any weights.
4. Install pinned Ollama ARM64; test 3B first. Test 7B only if measured headroom passes the same admission gate.
5. Run the paired benchmark and preserve sanitized receipts.
6. Configure systemd restart and a low-frequency systemd timer only after a real Vincent task passes.

Do not generate artificial load to evade idle-instance reclamation. Because an intermittent coding agent may fall below Oracle's published activity thresholds, A1 is a conditional experiment, not yet a reliable persistent host. No Oracle tenancy was accessed, no VM was created, and no paid account activation or resource was used.

## PocketPal phone inference

PocketPal is a separate on-device inference path. It runs GGUF models through llama.cpp and provides an optional OpenAI-compatible local API server. The direct structured-patch route has a PocketPal adapter; Vincent's repository context, Git worktree, patch validation and tests remain on the computer. The phone only performs model inference.

Constraints:
- The API server is loopback-only by default; enabling LAN access is required for another device.
- Use a strong API key and a trusted private LAN; never expose the endpoint publicly.
- Keep the model loaded. Android Auto Offload/Load can produce a no_model response if the model unloads.
- The API accepts chat completions but does not support tools; the local coding loop remains outside PocketPal.
- PocketPal's app-store API server requires Plus. The upstream project says official GitHub release APKs after v1.23.0 and source builds include Plus features. No paid activation is required for that route, but users should verify release provenance before sideloading.

Reference: https://github.com/a-ghorbani/pocketpal-ai/blob/main/docs/local-api-server.md

PocketPal is useful as an on-demand phone inference endpoint, not a reliable always-on CPU host. No app installation, model download or phone-side benchmark has been performed.
