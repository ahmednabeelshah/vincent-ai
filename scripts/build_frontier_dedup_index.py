"""Build deduplicated training index + conflict/contamination report.
Original batches are never modified; index points at first occurrence per normalized prompt."""
import argparse, hashlib, json, re
from collections import defaultdict
from pathlib import Path
def norm(s): return re.sub(r'\s+', ' ', str(s or '').strip().lower())
def h(s): return hashlib.sha256(norm(s).encode()).hexdigest()
def prompt_of(r): return r.get('prompt') or r.get('problem') or r.get('question') or r.get('instruction') or r.get('text') or ''
def answer_of(r): return r.get('answer') or r.get('final_answer') or r.get('response') or r.get('output') or r.get('solution') or ''
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-dir', required=True)
    ap.add_argument('--index-out', default='data/frontier_dedup_index.jsonl')
    ap.add_argument('--stats-out', default='data/frontier_dedup_stats.json')
    ap.add_argument('--contamination-paths', nargs='*', default=['vincent/evalab/tasks.py','benchmarks.yaml','data/routing'])
    a = ap.parse_args()
    files = sorted(Path(a.batch_dir).glob('batch_*.jsonl'), key=lambda p: int(re.search(r'(\d+)', p.stem).group(1)))
    seen = {}; answers = defaultdict(set); examples = {}; rows = 0
    for f in files:
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if not line.strip(): continue
            rows += 1; r = json.loads(line); ph = h(prompt_of(r)); ah = h(answer_of(r))
            answers[ph].add(ah)
            if ph not in seen:
                seen[ph] = {'prompt_hash': ph, 'batch_file': f.name, 'line': i, 'answer_hash': ah}
                examples[ph] = {'prompt': str(prompt_of(r))[:200], 'answers': []}
            if len(examples[ph]['answers']) < 3 and str(answer_of(r))[:200] not in examples[ph]['answers']:
                examples[ph]['answers'].append(str(answer_of(r))[:200])
    conflicts = {ph: len(v) for ph, v in answers.items() if len(v) > 1}
    # Contamination: normalized prompt hash vs lines/prompts in eval/panel/benchmark sources
    contam_hashes = set(); scanned = []
    for cp in a.contamination_paths:
        p = Path(cp)
        paths = [p] if p.is_file() else sorted(p.rglob('*')) if p.exists() else []
        for q in paths:
            if not q.is_file() or q.suffix not in ('.py','.yaml','.yml','.json','.jsonl','.md','.txt'): continue
            scanned.append(str(q))
            for line in q.read_text(errors='ignore').splitlines():
                line = line.strip().strip(',')
                if len(line) < 20: continue
                contam_hashes.add(h(line))
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict): contam_hashes.add(h(prompt_of(obj)))
                except Exception: pass
    overlap = sorted(set(seen) & contam_hashes)
    Path(a.index_out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.index_out, 'w') as out:
        for ph in seen: out.write(json.dumps(seen[ph]) + '\n')
    stats = {'files': len(files), 'rows': rows, 'unique_prompts': len(seen),
             'duplicate_prompt_rows': rows - len(seen),
             'conflicting_answer_prompts': len(conflicts),
             'max_distinct_answers_per_prompt': max(conflicts.values()) if conflicts else 1,
             'conflict_examples': [examples[ph] for ph in list(conflicts)[:5]],
             'contamination_scanned_files': scanned,
             'contamination_exact_normalized_overlap': len(overlap),
             'contamination_overlap_hashes': overlap[:20]}
    Path(a.stats_out).write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
if __name__ == '__main__': main()
