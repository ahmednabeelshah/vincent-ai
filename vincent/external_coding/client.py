"""Minimal Unity Gateway client for Vincent external coding."""
from __future__ import annotations
import json, os, re, time, urllib.error, urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

UNITY_GATEWAY_BASE_URL = "https://dbc-4f65fcb3-c7e8.cloud.databricks.com/ai-gateway/mlflow/v1"
MODEL_REGISTRY = {
    "reasoning": "system.ai.gpt-oss-120b",
    "coding": "system.ai.qwen35-122b-a10b",
    "debugging": "system.ai.qwen3-next-80b-a3b-instruct",
    "verification": "system.ai.llama-4-maverick",
}
SUPPLEMENTARY_MODELS = ("system.ai.gpt-oss-20b", "system.ai.gemma-3-12b",
                        "system.ai.grok-4-6", "system.ai.amazon-ergo-1-0")
CONTEXT_WINDOWS = {"system.ai.qwen35-122b-a10b": 262144,
                   "system.ai.gpt-oss-120b": 131072,
                   "system.ai.gpt-oss-20b": 131072,
                   "system.ai.gemma-3-12b": 131072,
                   "system.ai.grok-4-6": 500000}
FALLBACKS = {"reasoning": ("system.ai.gpt-oss-20b",),
             "coding": ("system.ai.qwen3-next-80b-a3b-instruct",),
             "debugging": ("system.ai.qwen35-122b-a10b",),
             "verification": ()}

class CodingEngineError(RuntimeError): pass
class ConfigurationError(CodingEngineError): pass
class ContextWindowError(CodingEngineError): pass
class EmptyModelResponse(CodingEngineError): pass
class ProviderError(CodingEngineError):
    def __init__(self, message, status_code=None, code="PROVIDER_ERROR"):
        super().__init__(message)
        self.status_code, self.code = status_code, code
class ModelUnavailableError(ProviderError): pass
class QuotaExceededError(ProviderError): pass
class AuthenticationError(ProviderError): pass

def estimate_tokens(value: str) -> int:
    return max(1, (len(value.encode("utf-8")) + 2) // 3)

def _secret_patterns():
    return (
        r"(?i)\bgh[pousr]_[A-Za-z0-9]{20,}\b",
        r"(?i)\bgithub_pat_[A-Za-z0-9_]{20,}\b",
        r"(?i)\bdapi[a-f0-9]{20,}\b",
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{12,}",
        r"(?i)\b(?:api[_-]?key|access[_-]?token|password|client[_-]?secret)\s*[:=]\s*[A-Za-z0-9._-]{8,}",
    )

def _safe_error(value):
    text = str(value or "provider request failed")
    for pattern in _secret_patterns():
        text = re.sub(pattern, "[REDACTED]", text)
    return text[:800]

def assert_public_text(value: str, field: str = "model input") -> None:
    for pattern in _secret_patterns():
        if re.search(pattern, value):
            raise CodingEngineError(f"Refusing to send {field}: secret-like value detected")

@dataclass
class ModelResponse:
    model: str
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    finish_reason: str = "stop"
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

class DatabricksClient:
    def __init__(self, token=None, *, base_url=UNITY_GATEWAY_BASE_URL, timeout=120):
        self._token = token if token is not None else os.environ.get("DATABRICKS_TOKEN", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = max(1.0, float(timeout))
        self.request_diagnostics = []
        self.current_stage = "initialization"
        self.last_http_status = None
    def __enter__(self):
        if not self._token: raise ConfigurationError("DATABRICKS_TOKEN is not configured")
        return self
    def __exit__(self, *_): self.close()
    def close(self): self._token = ""
    def _post(self, payload: Mapping[str, Any], timeout: float):
        if not self._token: raise ConfigurationError("DATABRICKS_TOKEN is not configured")
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, separators=(",", ":")).encode(),
            headers={"Authorization":"Bearer "+self._token,"Content-Type":"application/json",
                     "Accept":"application/json","User-Agent":"vincent-external-coding-engine/1.0"},
            method="POST")
        try:
            with urllib.request.urlopen(request, timeout=max(1.0, timeout)) as response:
                self.last_http_status = getattr(response, "status", 200)
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            self.last_http_status = exc.code
            raw = exc.read(4096).decode("utf-8", "replace")
            try:
                body=json.loads(raw); err=body.get("error",body)
                code=str(err.get("code") or err.get("type") or "") if isinstance(err,Mapping) else ""
                message=_safe_error(err.get("message",code) if isinstance(err,Mapping) else err)
            except (ValueError,TypeError): code,message="",_safe_error(raw)
            low=(code+" "+message).lower()
            if exc.code==429 or "quota" in low or "rate_limit" in low:
                raise QuotaExceededError(message,exc.code,"QUOTA_OR_RATE_LIMIT") from None
            if exc.code in (401,403):
                raise AuthenticationError(message,exc.code,"AUTH_OR_PERMISSION") from None
            if exc.code==404: raise ModelUnavailableError(message,exc.code,"MODEL_NOT_FOUND") from None
            raise ProviderError(message,exc.code,"HTTP_PROVIDER_ERROR") from None
        except (urllib.error.URLError,TimeoutError,OSError) as exc:
            self.last_http_status = None
            raise ProviderError(_safe_error(type(exc).__name__),code="TRANSPORT_ERROR") from None
        if not isinstance(data,Mapping): raise ProviderError("Malformed JSON response",code="MALFORMED_RESPONSE")
        return data
    def complete(self, model, messages, *, deadline=None):
        valid=set(MODEL_REGISTRY.values()) | set(SUPPLEMENTARY_MODELS)
        if model not in valid: raise ConfigurationError("Model not in verified catalog registry")
        conversation=[{"role":str(m["role"]),"content":str(m.get("content",""))} for m in messages]
        if not conversation or conversation[0]["role"]!="system": raise ValueError("System message must be first")
        output=[]; prompt_tokens=completion_tokens=requests=0; finish="stop"
        while True:
            if deadline is not None and time.monotonic()>=deadline:
                raise ProviderError("Cycle continuation deadline reached",code="CYCLE_DEADLINE")
            window=CONTEXT_WINDOWS.get(model)
            if window and estimate_tokens("\n".join(m["content"] for m in conversation)) > window:
                raise ContextWindowError("Prompt context exceeds reserved model window")
            timeout=self.timeout if deadline is None else min(self.timeout,max(1.0,deadline-time.monotonic()))
            # Provider-native output limits apply. No max_tokens or max_completion_tokens is sent.
            input_tokens = estimate_tokens("\n".join(m["content"] for m in conversation))
            try:
                data=self._post({"model":model,"messages":conversation},timeout)
            except Exception as exc:
                from .diagnostics import classify_error, safe_request_record
                self.request_diagnostics.append(safe_request_record(
                    stage=self.current_stage, model=model, http_status=self.last_http_status,
                    input_tokens=input_tokens, completion_status="FAILED",
                    error_category=classify_error(exc, self.current_stage)))
                raise
            requests+=1
            choices=data.get("choices")
            if not isinstance(choices,list) or not choices or not isinstance(choices[0],Mapping):
                from .diagnostics import safe_request_record
                usage=data.get("usage") if isinstance(data.get("usage"),Mapping) else {}
                self.request_diagnostics.append(safe_request_record(
                    stage=self.current_stage, model=model, http_status=self.last_http_status,
                    input_tokens=int(usage.get("prompt_tokens") or input_tokens),
                    output_tokens=int(usage.get("completion_tokens") or 0),
                    completion_status="FAILED", error_category="MODEL_RESPONSE"))
                raise ProviderError("Missing completion choice",code="MISSING_CHOICE")
            choice=choices[0]; message=choice.get("message") if isinstance(choice.get("message"),Mapping) else {}
            text=message.get("content")
            if isinstance(text,list):
                text="\n".join(str(p.get("text","")) for p in text if isinstance(p,Mapping) and p.get("type") in ("text","output_text"))
            text=text.strip() if isinstance(text,str) else ""
            usage=data.get("usage") if isinstance(data.get("usage"),Mapping) else {}
            prompt_tokens+=int(usage.get("prompt_tokens") or 0)
            completion_tokens+=int(usage.get("completion_tokens") or 0)
            finish=str(choice.get("finish_reason") or "unknown")
            if text:
                from .diagnostics import safe_request_record
                self.request_diagnostics.append(safe_request_record(
                    stage=self.current_stage, model=model, http_status=self.last_http_status,
                    input_tokens=int(usage.get("prompt_tokens") or input_tokens),
                    output_tokens=int(usage.get("completion_tokens") or 0),
                    completion_status="CONTINUATION_REQUIRED" if finish in ("length","max_tokens") else "COMPLETED"))
                output.append(text); conversation.append({"role":"assistant","content":text})
                if finish not in ("length","max_tokens"):
                    return ModelResponse(model,"\n".join(output).strip(),prompt_tokens,completion_tokens,requests,finish)
                conversation.append({"role":"user","content":"Continue where the previous response stopped. Do not repeat content; return only the remaining final artifact."})
                continue
            # Reasoning-only metadata is never copied to messages, logs, or saved receipts.
            if message.get("reasoning_content") or message.get("reasoning") or message.get("analysis"):
                from .diagnostics import safe_request_record
                self.request_diagnostics.append(safe_request_record(
                    stage=self.current_stage, model=model, http_status=self.last_http_status,
                    input_tokens=int(usage.get("prompt_tokens") or input_tokens),
                    output_tokens=int(usage.get("completion_tokens") or 0),
                    completion_status="NO_FINAL_TEXT_CONTINUATION"))
                conversation.extend([{"role":"assistant","content":""},
                    {"role":"user","content":"Return the final answer now. Do not provide hidden reasoning. Output only the requested artifact."}])
                continue
            from .diagnostics import classify_error, safe_request_record
            empty_error = EmptyModelResponse("empty")
            self.request_diagnostics.append(safe_request_record(
                stage=self.current_stage, model=model, http_status=self.last_http_status,
                input_tokens=int(usage.get("prompt_tokens") or input_tokens),
                output_tokens=int(usage.get("completion_tokens") or 0),
                completion_status="FAILED", error_category=classify_error(empty_error, self.current_stage)))
            raise EmptyModelResponse("Provider returned no final text")
    def complete_role(self, role, messages, *, deadline=None):
        if role not in MODEL_REGISTRY: raise ConfigurationError("Unknown model role")
        for index, model in enumerate((MODEL_REGISTRY[role],)+FALLBACKS[role]):
            try: return self.complete(model,messages,deadline=deadline)
            except ModelUnavailableError:
                if index==len(FALLBACKS[role]): raise
            except (QuotaExceededError,AuthenticationError,ProviderError):
                # Quota, auth, permission and transient failures never trigger a fallback.
                raise
