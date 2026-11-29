import argparse
import json,sys,random,statistics
from pathlib import Path
import torch
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"bench"))
import run as bench
import own_hip as tiled

parser = argparse.ArgumentParser(description="Compare HIP value rows per lane group.")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
data={}
for batch in (1,16,32,48):
    c=bench.fixture(batch,37)
    bench.reset(c)
    inputs=bench.prepare(c,'own_inv_beta')
    graphs={}
    for rows in (1,2,4,8,16):
        tiled.VALUE_ROWS=rows
        arm='own_hip_inv_beta'
        sys.modules['own_hip']=tiled
        for _ in range(2):
            bench.update(c,inputs,arm)
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(3):
                out=bench.update(c,inputs,arm)
        graphs[rows]=(g,out)
    samples={r:[] for r in graphs}
    rng=random.Random(571)
    for r,(g,_) in graphs.items():g.replay()
    torch.cuda.synchronize()
    for _ in range(7):
        order=list(graphs); rng.shuffle(order)
        for r in order:
            s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(5):graphs[r][0].replay()
            e.record(); e.synchronize()
            samples[r].append(s.elapsed_time(e)*1000/15)
    data[batch]=samples
    print(batch,{r:round(statistics.median(a),2) for r,a in samples.items()},flush=True)
    bench.save(args.output, data)
    del c,inputs,graphs,out,g
    torch.cuda.empty_cache()
