"""Summarize saved graph samples without guessing missing measurements."""
import argparse, csv, json, statistics
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent.parent
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('--run-dir', type=Path, default=root/'run', help='Directory containing the measured JSON and clock log')
cli.add_argument('--output-dir', type=Path, required=True, help='Destination for summary.json and chain_bs1_48.csv')
def load(directory, name):
    return json.loads((directory/(name+'.json')).read_text())
def records(directory, name):
    return {x['batch']:x['results'] for x in load(directory, name)['records']}
def fmt(x): return f'{x:.2f}'
def med(x): return x['median_us']
def timing(rows,b,arm):return med(rows[b]['chain'][arm])
def tag_rate(rows,base,arm):
    ratios=[timing(rows,b,arm)/timing(rows,b,base) for b in sorted(rows)]
    return dict(points=len(ratios),wins=sum(x<1 for x in ratios),
                geometric_mean_latency_reduction_pct=100*(1-statistics.geometric_mean(ratios)),
                min_reduction_pct=100*(1-max(ratios)),max_reduction_pct=100*(1-min(ratios)))
def checked(directory, name):
    per_arm={}
    for row in load(directory, name)['records']:
        for arm,v in row['results'].items():
            a=per_arm.setdefault(arm,dict(cases=0,all_bits=0,output_different=0,snapshot_different=0,
                                          output_max_abs=0.,snapshot_max_abs=0.))
            a['cases']+=1; a['all_bits']+=int(v['all_bits'])
            for key in ('output','snapshot'):
                a[key+'_different']+=sum(z['unequal_bits'] for z in v[key])
                a[key+'_max_abs']=max(a[key+'_max_abs'],max(z['max_abs'] for z in v[key]))
    return per_arm
def main():
    args=cli.parse_args()
    r=args.run_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scan=records(r,'bs1_48')
    assert sorted(scan)==list(range(1,49))
    csvfile=args.output_dir/'chain_bs1_48.csv'
    arms=list(scan[1]['chain'])
    with csvfile.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['batch']+[a+'_us' for a in arms])
        for b in sorted(scan):w.writerow([b]+[round(timing(scan,b,a),4) for a in arms])
    best=min((a for a in arms if a.startswith('own_hip')),key=lambda a:statistics.geometric_mean(timing(scan,b,a) for b in scan))
    pairs=[('aiter_triton_packed',best),('aiter_hip_packed',best),('aiter_hip_dense',best),
           ('aiter_triton_dense',best),('aiter_hip_packed','aiter_hip_dense'),
           ('own_hip_dense','own_hip_inv'),('own_hip_dense','own_hip_beta'),('own_hip_dense','own_hip_inv_beta')]
    obj=dict(best_fixed_own=best,scan={str(b):{a:round(timing(scan,b,a),3) for a in arms} for b in (1,16,32,48)},
             comparisons={base+' -> '+arm:tag_rate(scan,base,arm) for base,arm in pairs},
             final_check=checked(r,'final_check'),padded=checked(r,'padded'),front1check=checked(r,'front1check'),
             chosen_hip_rows=(r/'selection.sh').read_text().strip(),chosen_front_warps=(r/'front_choice.sh').read_text().strip(),
             sampled_clocks=dict(Counter(' '.join(x.split()[1:]) for x in (r/'clocks.log').read_text().splitlines() if len(x.split())==4)),
             gate_test={k:v for k,v in load(r,'check_gate_weights').items() if k!='mismatches'},
             real_weight_mismatches=len(load(r,'check_gate_weights')['mismatches']))
    obj['commit_roundtrip']=load(r,'commit_roundtrip')['passed']
    obj['bs32_stage']={n:{stage:{a:round(med(v),3) for a,v in vals.items()} for stage,vals in records(r,n)[32].items()} for n in ('perf4','front1perf')}
    with (args.output_dir/'summary.json').open('w', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(obj,indent=2)+'\n')
    print('winner',best);print(json.dumps(obj['comparisons'],indent=1));print(json.dumps(obj['scan'],indent=1))
if __name__=='__main__':main()
