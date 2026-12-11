import {test} from 'node:test';
import assert from 'node:assert/strict';
import {reviewGrant} from './gptoss-validation-review.mjs';
const cases = [
  [
    "valid schema",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    true
  ],
  [
    "wrong account",
    {
      "account": "primary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "training",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "train",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "wrong GPU",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "rtx6000",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "wrong profile",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "other",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "wrong commit",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "wrong notebook",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "wrong config",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "cccccccccccccccccccccccccccccccccccccccc",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "two GPUs",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 2,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "paid",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": true,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "retry",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 1,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "fallback",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": true,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "expired",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    15000,
    false
  ],
  [
    "future",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    999,
    false
  ],
  [
    "too long",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 100000,
      "timeout_seconds": 3600
    },
    2000,
    false
  ],
  [
    "timeout exceeds window",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 14000
    },
    2000,
    false
  ],
  [
    "extra field",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600,
      "override": true
    },
    2000,
    false
  ],
  [
    "malformed",
    null,
    2000,
    false
  ],
  [
    "bad clock",
    {
      "account": "secondary",
      "model": "gpt-oss-20b",
      "stage": "validate",
      "platform": "a10g",
      "profile": "gptoss_a10g_quality",
      "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
      "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
      "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
      "max_gpu": 1,
      "paid_resources": false,
      "max_retries": 0,
      "fallback": false,
      "not_before": 1000,
      "expires": 15000,
      "timeout_seconds": 3600
    },
    null,
    false
  ]
];
for (const [label,g,now,valid] of cases) test(label,()=>{const r=reviewGrant(JSON.stringify(g),now);assert.equal(r.valid,valid);assert.equal(r.executable,false);});
