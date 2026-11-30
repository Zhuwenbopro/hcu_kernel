import csv
import json
from pathlib import Path
import statistics

dst = Path('results')
metrics = {}
all_rows = []
for tag in ('hip-forward','hip-reverse','final-forward','final-reverse'):
    src = json.loads((dst/f'{tag}.json').read_text())
    ref = 'hip16' if tag.startswith('final') else 'baseline'
    records = sorted(src['records'], key=lambda r:r['batch'])
    assert [r['batch'] for r in records] == list(range(1,49))
    assert all(len(v['samples_us']) == src['rounds']
               for r in records for st in r['stages'].values() for v in st.values())
    stages = {}
    for st, first in records[0]['stages'].items():
        stage = {}
        for arm in first:
            if arm == ref:
                continue
            pairs = [(r['batch'],r['stages'][st][ref]['median_us'],r['stages'][st][arm]['median_us'])
                     for r in records]
            ratios = [new/base for _,base,new in pairs]
            out = dict(geomean_reduction_pct=100*(1-statistics.geometric_mean(ratios)),
                       wins=sum(p<1 for p in ratios),
                       smallest_batch_win=next((b for b,a,z in pairs if z<a),None),
                       first_sustained_win=next((b for b,_,_ in pairs
                                                 if all(z<a for n,a,z in pairs if n>=b)),None),
                       points=[dict(batch=b,hip16_us=a,candidate_us=z,reduction_pct=100*(1-z/a))
                               for b,a,z in pairs if b in (1,8,16,32,48)])
            stage[arm]=out
            for b,a,z in pairs:
                all_rows.append(dict(run=tag,stage=st,arm=arm,batch=b,hip16_us=a,candidate_us=z,
                                     reduction_pct=100*(1-z/a)))
        stages[st]=stage
    metrics[tag]=stages
with (dst/'by-batch.csv').open('w',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=tuple(all_rows[0]))
    writer.writeheader()
    writer.writerows(all_rows)
(dst/'summary.json').write_text(json.dumps(metrics,indent=2)+'\n')
for tag,stages in metrics.items():
    print(tag)
    for stage,arms in stages.items():
        for arm,out in arms.items():
            print(stage,arm, f'{out["geomean_reduction_pct"]:+.2f}%', f'{out["wins"]}/48',
                  'sustained',out['first_sustained_win'],
                  [(p['batch'],round(p['hip16_us'],3),round(p['candidate_us'],3)) for p in out['points']])
