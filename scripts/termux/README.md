# Vincent V7 controller (Termux)

Runs the V7 memory notebook (`notebooks/vincent_quant_32b_a10_v7_memory.ipynb`) from a phone: import, launch one
owner-confirmed run, follow it, fetch the exit JSON, print the memory measurements.

**Credentials.** The controller uses only the Databricks CLI profile already saved on the device
(`databricks auth login` once). It passes `--profile <name>` (`VINCENT_DATABRICKS_PROFILE`, else
`DATABRICKS_CONFIG_PROFILE`, else `DEFAULT`) and never asks for, reads, prints or stores a token. Its settings file
holds non-secret run parameters, and the controller refuses any entry that looks like a credential.

**GPU guard.** Only `launch` starts compute. It needs an interactive terminal, prints the full plan, and sends the run
only after you type `I-RUN-THIS-ON-ONE-A10G` by hand; the notebook checks the phrase again. There is no scheduling, no
retry and no automatic relaunch.

## One-time setup

```bash
pkg install python git
```

Install the Databricks CLI for linux/arm64 and log in once with `databricks auth login`.

```bash
git clone -b dev/quant-intelligence https://github.com/ahmednabeelshah/vincent-ai ~/vincent-ai
```

```bash
mkdir -p ~/.config/vincent && cp ~/vincent-ai/scripts/termux/v7.env.example ~/.config/vincent/v7.env
```

Edit `~/.config/vincent/v7.env`:

- `VINCENT_JOB_ID` (an existing A10G job whose notebook task is the V7 notebook), or `VINCENT_CLUSTER_ID` +
  `VINCENT_NOTEBOOK_PATH`;
- `REPO_ROOT` (the workspace Git folder);
- `CKPT_DEST` (a Unity Catalog Volume, new for V7);
- `LICENSE_ACK`.

## Each run

```bash
~/vincent-ai/scripts/termux/vincent_v7.sh doctor
```

Checks the CLI, the saved profile and the settings.

```bash
~/vincent-ai/scripts/termux/vincent_v7.sh sync
```

Fast-forwards the local clone and puts the workspace Git folder on `dev/quant-intelligence`.

```bash
~/vincent-ai/scripts/termux/vincent_v7.sh import
```

Uploads the V7 notebook to `VINCENT_NOTEBOOK_PATH`.

```bash
~/vincent-ai/scripts/termux/vincent_v7.sh plan STAGES=stress
```

Prints the request; nothing is sent.

```bash
~/vincent-ai/scripts/termux/vincent_v7.sh launch STAGES=stress
```

Asks for the typed phrase, then launches.

```bash
~/vincent-ai/scripts/termux/vincent_v7.sh wait
```

Polls the last run, then prints the summary.

```bash
~/vincent-ai/scripts/termux/vincent_v7.sh result RUN_ID
```

Fetches the exit JSON into `~/.local/state/vincent/results/` and summarises it.

`REPO_COMMIT` defaults to the local clone's HEAD, so the notebook refuses a workspace checkout at any other commit.

The summary lists, for every phase, allocated / reserved / cached-unused / largest free block / device free. It also
shows:

- the live offload-equivalence result;
- the stress peak against the 0.90 limit;
- the per-layer forward/backward peaks;
- for every failure, the exact numbers, the allocator's out-of-memory figures, and the path of the full capture in
  `<CKPT_DEST>/memory/`.

The allocator trace (`memory_history_*.pickle`) can be opened at <https://pytorch.org/memory_viz>; the file is read
locally in the browser.
