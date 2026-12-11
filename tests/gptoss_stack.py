"""Module-level gate for tests that need the GPT-OSS stack (transformers >= 5 with GptOss).

The legacy CI job pins transformers<5; there these modules are skipped with an explicit reason.
The dedicated GPT-OSS CI job installs the tested stack and runs them.
"""
import pytest


def require_gptoss_stack():
    t = pytest.importorskip("transformers")
    major = int(t.__version__.split(".")[0])
    if major < 5 or not hasattr(t, "GptOssForCausalLM"):
        pytest.skip(f"GPT-OSS stack needs transformers>=5 with GptOss (found {t.__version__})", allow_module_level=True)
