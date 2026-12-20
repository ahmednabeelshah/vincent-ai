export const QWEN_MODELS = Object.freeze([
  { id: "qwen/qwen3-coder:free", provider: "openrouter", freeOnly: true, enabled: true },
  { id: "qwen/qwen3-coder-480b-a35b-instruct:free", provider: "openrouter", freeOnly: true, enabled: false, reason: "Exact live model availability and zero-cost response contract not yet verified." }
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
