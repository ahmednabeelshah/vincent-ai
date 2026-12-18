# Vincent Unified research lab

The lab learns small programs from structured examples. It works without an external AI service. It includes a numerical skill learner, a neural instruction reader and the [study record](docs/research_intelligence/LAB.md). The original 617M model is separate and unchanged.

### Run offline

Use Linux, Python 3.12 and the repository CPU lock. Installation needs network access once. From the repository root on the research branch run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
python -m pip install --only-binary=:all: -r experiments/v9b_next/requirements.lock
python -m pip check
python -m vincent.lab predict trading '{"quantity":3,"entry":102,"exit":111,"fee_per_side":1,"funding":2}'
python -m vincent.lab sequence 'keep unique then sort descending then double values' '[3,1,3,-2]'
python -m vincent.lab learn lab_requests/current.json --output /tmp/vincent-demo
```

The first two commands after installation give 19 and [6, 2, -4]. The last creates a directory named after the data digest. The journal, status and research history remain there. Only candidates exact on development rows get a skills.json. Pass that file to predict with --skills to use an experimental candidate. To interrupt at an event boundary use --limit 2. Repeat with the same output directory and request to resume. Use a fresh directory for changed code. The native resource gate checks package versions, CPU-only PyTorch and address-space limits. The portable companion can be generated with just Python by running `python tools/vincent_lab/portable.py Vincent_Offline_Lab.html`. Open it in a browser. It embeds the saved weights, requires no network and includes a separate, smaller two-variable rule search in memory.

### What happens automatically

A push changing [the current public fixture](lab_requests/current.json) on this branch triggers [one bounded CPU job](.github/workflows/vincent-learn.yml). It runs the full learner on that file, checks restart, and stores a candidate and journal as public run artifacts for 30 days. There is no polling loop. A new runner starts with a new directory. A repeat push can run again. The job cannot write back to the repository. Keep private or real market data out of this workflow. A CLI research directory on an approved persistent machine survives process restarts. Its SQLite checks detect broken chains, not a malicious administrator or deletion of an entire valid suffix.

The learner accepts one to eight numeric columns, one scalar output and 8–2,048 distinct examples in each of train and dev. It validates inputs, trains on self-generated interventions, ranks new features using the v2 controller, and checks errors before keeping a change. It retains every previously exact dev row. A finite search over simpler alternatives can repair a dead end. The search stops after a solution or the trial budget. Novel tasks outside its grammar may finish on hold. Development accuracy is used for selection, so independent testing is required before trusting a new skill. Read the raw journal for retained and rejected proposals. VRI exports mark all trials as ineligible for scientific review.

### Validation

Tests and exact studies use GitHub public CPU, with no external model calls. The project workflow runs the lab tests, portable regression and CLI smoke tests. Costly studies require explicit commit markers on relevant source changes. Historical results come from immutable commits. Do not rerun a completed study to generate activity. Reports in [receipts](docs/research_intelligence/receipts) use the run ID in each filename. In numerical receipts the compact tests array records panel, control, mean paired change, Holm-adjusted p and exploratory superiority in order. No private model acceptance is implied.
