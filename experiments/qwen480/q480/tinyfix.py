"""Tiny Qwen3-MoE fixture: real transformers checkpoint layout served by a local HTTP range server."""
import http.server
import json
import os
import re
import threading
import time

import torch

TINY = dict(
    architectures=["Qwen3MoeForCausalLM"], vocab_size=160, hidden_size=64, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=8, num_experts_per_tok=2,
    moe_intermediate_size=32, intermediate_size=96, norm_topk_prob=True, rms_norm_eps=1e-6, rope_theta=1e7,
    rope_scaling=None, max_position_embeddings=512, hidden_act="silu", tie_word_embeddings=False,
    decoder_sparse_step=1, mlp_only_layers=[], attention_bias=False, router_aux_loss_coef=0.0,
    use_sliding_window=False, sliding_window=None, eos_token_id=1, bos_token_id=0, torch_dtype="bfloat16",
)


def build_tiny(outdir, seed=0, shard="2KB"):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3MoeConfig(**{k: v for k, v in TINY.items() if k != "architectures"})
    cfg._attn_implementation = "eager"
    model = Qwen3MoeForCausalLM._from_config(cfg, torch_dtype=torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p, dtype=torch.float32).to(p.dtype) * (0.5 if p.dim() == 1 else 0.08))
    model.eval()
    model.save_pretrained(outdir, max_shard_size=shard, safe_serialization=True)
    return model


class _H(http.server.BaseHTTPRequestHandler):
    root = "."
    corrupt = None
    redirect = True
    log = []
    delay_s = 0.0

    def log_message(self, *a):
        pass

    def _file(self):
        m = re.match(r"^/(?:cdn|[^/]+/[^/]+/resolve/[^/]+)/(.+)$", self.path)
        return os.path.join(self.root, m.group(1)) if m else None

    def do_HEAD(self):
        f = self._file()
        if f is None or not os.path.exists(f):
            self.send_error(404)
            return
        size = os.path.getsize(f)
        if self.path.startswith("/cdn/") or not self.redirect:
            self.send_response(200)
            self.send_header("Content-Length", str(size))
        else:
            self.send_response(302)
            self.send_header("Location", f"http://{self.headers['Host']}/cdn/{os.path.basename(f)}")
            self.send_header("x-linked-size", str(size))
            self.send_header("x-linked-etag", '"deadbeef"')
            self.send_header("x-repo-commit", "tinyrev")
        self.end_headers()

    def do_GET(self):
        f = self._file()
        if f is None or not os.path.exists(f):
            self.send_error(404)
            return
        size = os.path.getsize(f)
        rng = self.headers.get("Range")
        if not rng:
            data = open(f, "rb").read()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        a, b = re.match("bytes=([0-9]+)-([0-9]+)", rng).groups()
        a, b = int(a), min(int(b), size - 1)
        with open(f, "rb") as fh:
            fh.seek(a)
            data = bytearray(fh.read(b - a + 1))
        if self.delay_s:
            time.sleep(self.delay_s)
        _H.log.append((os.path.basename(f), a, b))
        if _H.corrupt and _H.corrupt(os.path.basename(f), a, b):
            data[0] ^= 0xFF
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(bytes(data))


def serve(root):
    _H.root = root
    _H.log = []
    _H.delay_s = 0.0
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", _H
