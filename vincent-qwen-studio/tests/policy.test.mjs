import test from "node:test";
import assert from "node:assert/strict";
import { QWEN_MODELS, EXACT_QWEN_MODEL_ID, EXACT_QWEN_REVISION, selectQwenModel, assertZeroCostQwenResponse } from "../src/qwen-policy.mjs";

test("no provider route is enabled until exact Qwen availability and zero-cost billing are proven", () => {
  assert.equal(QWEN_MODELS.some(item => item.enabled), false);
  assert.equal(QWEN_MODELS.find(item => item.id === EXACT_QWEN_MODEL_ID).revision, EXACT_QWEN_REVISION);
  assert.throws(() => selectQwenModel(EXACT_QWEN_MODEL_ID), /MODEL_NOT_ALLOWLISTED_OR_DISABLED/);
  assert.equal(QWEN_MODELS.find(item => item.id === "qwen/qwen3-coder:free").enabled, false);
  assert.equal(QWEN_MODELS.find(item => item.id === "qwen3-coder-next").enabled, false);
  assert.throws(() => selectQwenModel("qwen/qwen3-coder:free"), /MODEL_NOT_ALLOWLISTED_OR_DISABLED/);
  assert.throws(() => selectQwenModel("qwen3-coder-next"), /MODEL_NOT_ALLOWLISTED_OR_DISABLED/);
  assert.throws(() => selectQwenModel("openrouter/free"), /MODEL_NOT_ALLOWLISTED_OR_DISABLED/);
  assert.throws(() => selectQwenModel("qwen/qwen3-coder-480b-a35b-instruct:free"), /MODEL_NOT_ALLOWLISTED_OR_DISABLED/);
});

test("response validation still requires exact model identity and explicit numeric zero cost", () => {
  assert.equal(assertZeroCostQwenResponse({ model: "qwen/qwen3-coder:free", usage: { cost: 0 } }, "qwen/qwen3-coder:free"), true);
  assert.throws(() => assertZeroCostQwenResponse({ model: "other", usage: { cost: 0 } }, "qwen/qwen3-coder:free"), /MODEL_IDENTITY_MISMATCH/);
  assert.throws(() => assertZeroCostQwenResponse({ model: "qwen/qwen3-coder:free", usage: {} }, "qwen/qwen3-coder:free"), /ZERO_COST_NOT_PROVEN/);
  assert.throws(() => assertZeroCostQwenResponse({ model: "qwen/qwen3-coder:free", usage: { cost: 0.0001 } }, "qwen/qwen3-coder:free"), /ZERO_COST_NOT_PROVEN/);
});
