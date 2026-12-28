import os, sys
src = open('scripts/run_github_native_v9_1b.py').read().splitlines(True)
block = [
"            _fd = os.environ.get('FRONTIER_DATA_DIR', '')\n",
"            if _fd:\n",
"                from vincent.datafactory.frontier_loader import load_frontier_texts\n",
"                _texts, _stats = load_frontier_texts(_fd)\n",
"                _run = int(os.environ.get('GITHUB_RUN_NUMBER', '0'))\n",
"                _start = (_run * 500) % max(1, len(_texts))\n",
"                _rot = (_texts[_start:] + _texts[:_start])[:500]\n",
"                teacher_all_texts.extend(_rot)\n",
"                print('FRONTIER_LOADER consumed', len(_rot), 'files', _stats.get('files'), 'total', len(_texts), flush=True)\n",
]
idx = next(i for i, l in enumerate(src) if l.strip().startswith('teacher_candidates_slice'))
out = ''.join(src[:idx] + block + src[idx:])
code = compile(out, 'scripts/run_github_native_v9_1b.py', 'exec')
exec(code, {'__name__': '__main__', '__file__': 'scripts/run_github_native_v9_1b.py'})
