import test from "node:test";
import assert from "node:assert/strict";
import { selectQwenModel, assertZeroCostQwenResponse } from "../src/qwen-policy.mjs";

test("only enabled exact Qwen free model is admitted", () => {
  assert.equal(selectQwenModel("qwen/qwen3-coder:free").enabled, true);
  assert.throws(() => selectQwenModel("openrouter/free"), /MODEL_NOT_ALLOWLISTED_OR_DISABLED/);
  assert.throws(() => selectQwenModel("qwen/qwen3-coder-480b-a35b-instruct:free"), /MODEL_NOT_ALLOWLISTED_OR_DISABLED/);
});
test("response must prove exact model identity and zero cost", () => {
  assert.equal(assertZeroCostQwenResponse({ model: "qwen/qwen3-coder:free", usage: { cost: 0 } }, "qwen/qwen3-coder:free"), true);
  assert.throws(() => assertZeroCostQwenResponse({ model: "other", usage: { cost: 0 } }, "qwen/qwen3-coder:free"), /MODEL_IDENTITY_MISMATCH/);
  assert.throws(() => assertZeroCostQwenResponse({ model: "qwen/qwen3-coder:free", usage: {} }, "qwen/qwen3-coder:free"), /ZERO_COST_NOT_PROVEN/);
  assert.throws(() => assertZeroCostQwenResponse({ model: "qwen/qwen3-coder:free", usage: { cost: 0.0001 } }, "qwen/qwen3-coder:free"), /ZERO_COST_NOT_PROVEN/);
});
