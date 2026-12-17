# to-json.py — reads every .toml or .yml file in a folder (parsing only: nothing in them is executed; YAML is read with
# safe_load) and writes one JSON line per file: {"file": name, "data": parsed}. Unreadable files are skipped and counted.
#   python -I scripts/corpus/to-json.py <dir> <out.jsonl>
import sys, os, json, tomllib
import yaml

src, out = sys.argv[1], sys.argv[2]
ok = bad = 0
with open(out, 'w', encoding='utf-8', newline='\n') as f:
    for name in sorted(os.listdir(src)):
        p = os.path.join(src, name)
        try:
            if name.endswith('.toml'):
                with open(p, 'rb') as h: data = tomllib.load(h)
            elif name.endswith('.yml') or name.endswith('.yaml'):
                with open(p, 'r', encoding='utf-8', errors='replace') as h: data = yaml.safe_load(h)
            else:
                continue
            f.write(json.dumps({'file': name, 'data': data}, default=str) + '\n'); ok += 1
        except Exception:
            bad += 1
print(f'{ok} parsed, {bad} unreadable')
