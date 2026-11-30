import csv
from pathlib import Path
import json
import statistics

root=Path('results/pmc')
result={}
for folder in sorted(p for p in root.iterdir() if p.is_dir()):
    f=folder/'pmc.csv'
    if not f.exists():
        continue
    with f.open(newline='') as s:
        data=list(csv.DictReader(s))
    pattern='logged_gdn_verify4' if folder.name.startswith('hip') else '_verify'
    rows = [x for x in data if pattern in x['KernelName']]
    if not rows:
        print(folder.name,'no kernel rows',[(r['KernelName'],r['grd'],r['wgr']) for r in data[-7:]])
        continue
    print(folder.name,'rows',len(rows),'kernel',rows[0]['KernelName'])
    metrics=('SQ_INSTS_VMEM_RD','SQ_INSTS_VALU','SQ_INSTS_LDS','SQ_LDS_BANK_CONFLICT',
             'SQ_WAIT_INST_LDS','arch_vgpr','sgpr','wgr','grd','lds','scr')
    vals = {m:[int(r[m]) for r in rows] for m in metrics}
    vals['TCC_EA_RDREQ.total']=[sum(int(v) for k,v in r.items() if k.startswith('TCC_EA_RDREQ[')) for r in rows]
    vals['TA_FLAT_READ_WAVEFRONTS.total']=[sum(int(v) for k,v in r.items() if k.startswith('TA_FLAT_READ_WAVEFRONTS[')) for r in rows]
    cols={m:dict(median=statistics.median(v),min=min(v),max=max(v))
          for m,v in vals.items()}
    result[folder.name]=dict(kernel=rows[0]['KernelName'],dispatches=len(rows),metrics=cols)
    print({m:c for m,c in cols.items() if m in ('SQ_INSTS_VMEM_RD','TCC_EA_RDREQ.total','SQ_INSTS_VALU','SQ_INSTS_LDS','arch_vgpr','sgpr','lds','scr')})
(root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
