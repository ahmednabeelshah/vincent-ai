import os, sys
src = open('scripts/run_github_native_v9_1b.py').read().splitlines(True)
idx = next(i for i, l in enumerate(src) if l.strip().startswith('teacher_candidates_slice'))
pad = src[idx][:len(src[idx]) - len(src[idx].lstrip())]
raw = [
    "_fd = os.environ.get('FRONTIER_DATA_DIR', '')",
    "if _fd:",
    "    from vincent.datafactory.frontier_loader import load_frontier_texts",
    "    _texts, _stats = load_frontier_texts(_fd)",
    "    _run = int(os.environ.get('GITHUB_RUN_NUMBER', '0'))",
    "    _start = (_run * 500) % max(1, len(_texts))",
    "    _rot = (_texts[_start:] + _texts[:_start])[:500]",
    "    teacher_all_texts.extend(_rot)",
    "    print('FRONTIER_LOADER consumed', len(_rot), 'files', _stats.get('files'), 'total', len(_texts), flush=True)",
]
block = [pad + l + chr(10) for l in raw]
out = ''.join(src[:idx] + block + src[idx:])
code = compile(out, 'scripts/run_github_native_v9_1b.py', 'exec')
exec(code, {'__name__': '__main__', '__file__': 'scripts/run_github_native_v9_1b.py'})
