"""CPU continuation: read-only GPU cache plus a distinct append-only CPU journal."""
import re

SOURCE_ID = "86294418075cf781ce35993d480c4a94c2c99ed5bcc00d24ec89c9f7a759a562"
CANDIDATE = "482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566"

def gpu_record(name):
    return name in ("fresh-panel", "validation-after") or bool(re.fullmatch(
        r"(?:fixed|fixed-parity|fresh-v10|fresh-v7|fresh-v8|fresh-v9|fresh-v9b)-[0-9]{4}|baseline-score-(?:v7|v8|v9|v9b)", name))

def require_token_parity(gpu, cpu):
    if len(gpu) != len(cpu) or any(
        a.get("generated_ids") != b.get("generated_ids") or a.get("generated_text") != b.get("generated_text")
        for a, b in zip(gpu, cpu)
    ):
        raise ValueError("CPU/GPU exact generation parity failed; mixed-device quality claim refused")
    return len(gpu)

def overlay_class(Store):
    class Overlay(Store):
        def __init__(self, root, identity, *, original):
            super().__init__(root, identity, allow_snapshots=False)
            self.original = original
        def get_json(self, name):
            if gpu_record(name):
                value = self.original.get_json(name)
                if value is None:
                    raise ValueError("Missing required original GPU cache: " + name)
                return value
            return super().get_json(name)
        def put_json(self, name, value):
            if gpu_record(name):
                raise RuntimeError("Original GPU cache is read-only")
            return super().put_json(name, value)
    return Overlay

def original_readonly_class(Store):
    class Original(Store):
        def __init__(self, root, identity):
            from pathlib import Path
            from .v10_resume import digest
            self.root = Path(root)
            self.identity = digest(identity)
            if self.root.is_symlink() or not self.root.is_dir():
                raise ValueError("Original GPU evidence missing")
        def put_json(self, *args, **kwargs):
            raise RuntimeError("Original GPU cache is read-only")
        def _write(self, *args, **kwargs):
            raise RuntimeError("Original GPU cache is read-only")
    return Original
