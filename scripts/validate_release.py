from pathlib import Path
import re, sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else '.').resolve()
required = [
    'README.md','requirements.txt','notebooks/01_extract_and_chunk.ipynb',
    'notebooks/08_full_pipeline.ipynb','gold/gold_label_final.csv',
    'results/service_pipeline_sample/final_k10_model_comparison.csv'
]
errors=[]
for rel in required:
    if not (root/rel).exists(): errors.append(f'Missing: {rel}')
for path in root.rglob('*'):
    if not path.is_file() or '.git' in path.parts: continue
    rel=path.relative_to(root).as_posix()
    if rel=='scripts/validate_release.py': continue
    if path.suffix.lower() not in {'.md','.txt','.json','.py','.ipynb','.csv'}: continue
    try: text=path.read_text(encoding='utf-8')
    except Exception: continue
    if re.search(r'/Users/[^/\s]+/', text): errors.append(f'Absolute user path: {rel}')
print(f'Repository: {root}')
print(f'Errors: {len(errors)}')
for e in errors: print('[error]',e)
if errors: raise SystemExit(1)
print('[ok] Repository validation passed.')
