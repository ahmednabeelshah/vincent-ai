export const EXACT_QWEN_MODEL_ID = "Qwen/Qwen3-Coder-480B-A35B-Instruct";
export const EXACT_QWEN_REVISION = "9d90cf8fca1bf7b7acca42d3fc9ae694a2194069";
export function hasExactQwenBinding(value) {
  return value?.modelId === EXACT_QWEN_MODEL_ID && value?.modelRevision === EXACT_QWEN_REVISION;
}
export const QWEN_MODELS = Object.freeze([
  Object.freeze({
    id: EXACT_QWEN_MODEL_ID,
    revision: EXACT_QWEN_REVISION,
    provider: "github-cpu-research",
    dtype: "BF16",
    freeOnly: true,
    enabled: false,
    reason: "Exact BF16 research execution has no validated interactive inference adapter or sustainable latency receipt. Do not enable or substitute another model."
  }),
  {
    id: "qwen/qwen3-coder:free",
    provider: "openrouter",
    freeOnly: true,
    enabled: false,
    reason: "OpenRouter removed this free route in November 2026; do not use the stale model ID."
  },
  {
    id: "qwen3-coder-next",
    provider: "dashscope",
    freeOnly: true,
    enabled: false,
    reason: "Potential Qwen-Coder route only. Account eligibility, Beijing-region free quota, zero-billing enforcement, API credentials and provider adapter are not verified or configured."
  }
]);

export function selectQwenModel(requested) {
  const model = QWEN_MODELS.find((item) => item.id === EXACT_QWEN_MODEL_ID && item.id === requested && item.revision === EXACT_QWEN_REVISION && item.enabled && item.freeOnly);
  if (!model) throw new Error("MODEL_NOT_ALLOWLISTED_OR_DISABLED");
  return model;
}

export function assertZeroCostQwenResponse(payload, expectedModel) {
  if (!payload || payload.model !== expectedModel) throw new Error("MODEL_IDENTITY_MISMATCH");
  const cost = payload.usage?.cost ?? payload.usage?.cost_details?.upstream_inference_cost;
  if (typeof cost !== "number" || cost !== 0) throw new Error("ZERO_COST_NOT_PROVEN");
  return true;
}
