from pathlib import Path
import json
import statistics

selected = {}
for tag in ('tune','tune2'):
    p=Path('results')/tag/'screen.json'
    if not p.is_file():
        continue
    rows=json.loads(p.read_text())
    assert [r['batch'] for r in rows] == [1,8,16,32,48]
    for arm in rows[0]['arms']:
        if arm.startswith('hip'):
            continue
        ratios = [r['arms'][arm]['median_us']/r['arms']['hip16']['median_us'] for r in rows]
        val = statistics.geometric_mean(ratios)
        if arm not in selected or val < selected[arm]['ratio']:
            selected[arm]=dict(arm=arm, ratio=val, stage=tag, ratios=ratios)
ranked = sorted(selected.values(),key=lambda x:x['ratio'])
assert ranked
(Path('results')/'rank-triton.json').write_text(json.dumps(ranked, indent=2)+'\n')
print(','.join(row['arm'] for row in ranked[:2]))
