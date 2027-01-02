# ws_review_licenses: licence and terms review

**Retrieval status: NOT VERIFIED.** On 2026-12-07 every host needed (huggingface.co, www.llama.com, ai.google.dev, openrouter.ai, arxiv) failed DNS resolution from this session, so no clause below was read from its source today. Everything is **recollection** of the terms as of the author's training data and may be out of date. No clause is quoted verbatim; paraphrases are marked. A human must read each `source` URL and set `verified_on` in `licenses.yaml` (this review does not set it). Not legal advice.

## Models

| Entry | Recalled licence | Fine-tune | Train on outputs | Attribution / naming | AUP | Source |
|---|---|---|---|---|---|---|
| Qwen/Qwen3-8B, 32B, 30B-A3B | Apache-2.0 (HF model card header) | allowed | allowed (Apache-2.0 has no output restriction) | keep LICENSE and NOTICE, state changes | none beyond Apache | https://huggingface.co/Qwen/Qwen3-32B |
| openai/gpt-oss-120b, 20b | Apache-2.0 plus a separate gpt-oss usage policy (recalled, paraphrase) | allowed | allowed per licence; the usage policy asks users to comply with applicable law and prohibits harmful uses | Apache notices | usage policy applies | https://huggingface.co/openai/gpt-oss-120b |
| meta-llama/Llama-3.3-70B-Instruct | Llama 3.3 Community License | allowed with conditions | recalled: outputs may be used to improve other models, but a model so trained must carry "Llama" at the start of its name (paraphrase, Llama 3.1 and later) | recalled: "Built with Llama" notice, licence copy to redistributors, 700M MAU clause | Llama AUP incorporated | https://www.llama.com/llama3_3/license/ |
| google/gemma-3-12b-it | Gemma Terms of Use (not an OSI licence) | allowed; derivatives are "Model Derivatives" that must pass on the use restrictions | recalled: outputs are not claimed by Google, but derivative models trained on outputs (synthetic data) count as Model Derivatives and inherit the restrictions (paraphrase, uncertain) | include terms copy and modification notice | Gemma Prohibited Use Policy incorporated | https://ai.google.dev/gemma/terms |
| gemini-api | Gemini API Additional Terms of Service | n/a | recalled: terms prohibit using the services to develop models that compete with Google's (paraphrase) | per ToS | Generative AI Prohibited Use Policy | https://ai.google.dev/gemini-api/terms |
| openrouter-free | OpenRouter ToS plus the terms of each routed provider/model | n/a | depends on underlying model; some free endpoints log prompts for training (recalled) | per model | per provider | https://openrouter.ai/terms |

## Consequences for the current `licenses.yaml`

* Qwen3 and gpt-oss entries (`allowed`) agree with recollection. Still verify the LICENSE file inside each repo, not just the card, and read the gpt-oss usage policy.
* Llama 3.3 `restricted` is the safe setting: the naming and attribution obligations conflict with an identity policy that hides vendor names. Keep blocked unless legal sign-off.
* Gemma 3 `output_distillation: unknown` is correct. Treat as blocked for data generation until the current terms are read.
* Gemini API and OpenRouter: keep as judge/eval-only; do not train on their outputs.

## Benchmarks (from `benchmarks.yaml`, not re-verified)

Licences are as transcribed there from dataset cards (recollection-level agreement): MMLU-Pro MIT, GPQA CC-BY-4.0, GSM8K MIT, MATH-500 MIT, HumanEval MIT, MBPP CC-BY-4.0, ARC CC-BY-SA-4.0, IFEval Apache-2.0, BBH MIT, LongBench MIT, SWE-bench MIT, HellaSwag MIT, TruthfulQA Apache-2.0. Points worth a human check: AIME problems are copyright MAA (the MIT label is on an HF mirror, not the problems); LiveCodeBench problem statements belong to the originating sites; ARC is share-alike (derived datasets inherit). Benchmarks are for evaluation only; never put them in training data (see decontamination in `ws_review.md`). GPQA authors ask that the data not be reproduced online in plain text (recalled canary policy); the repo stores no benchmark data.
