export const QWEN_MODELS = Object.freeze([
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
  const model = QWEN_MODELS.find((item) => item.id === requested && item.enabled && item.freeOnly);
  if (!model) throw new Error("MODEL_NOT_ALLOWLISTED_OR_DISABLED");
  return model;
}

export function assertZeroCostQwenResponse(payload, expectedModel) {
  if (!payload || payload.model !== expectedModel) throw new Error("MODEL_IDENTITY_MISMATCH");
  const cost = payload.usage?.cost ?? payload.usage?.cost_details?.upstream_inference_cost;
  if (typeof cost !== "number" || cost !== 0) throw new Error("ZERO_COST_NOT_PROVEN");
  return true;
}
