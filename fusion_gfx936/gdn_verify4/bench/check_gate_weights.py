"""Check all model-layer gate weights on synthetic projection/state tensors."""
import argparse,json,re,sys
from pathlib import Path
import torch
from safetensors import safe_open
import run as bench

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--model",type=Path,required=True,help="Qwen3.8-27B checkpoint directory")
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    wm=json.loads((args.model/"model.safetensors.index.json").read_text())["weight_map"]
    prefixes=sorted((key[:-len("A_log")] for key in wm if key.endswith(".linear_attn.A_log")),
                    key=lambda x:int(re.search(r"layers\.(\d+)\.",x).group(1)))
    if len(prefixes) != 48:
        raise ValueError(f"Expected 48 GDN layers in this checkpoint, found {len(prefixes)}")
    def weight(key):
        with safe_open(str(args.model/wm[key]),framework="pt",device="cpu") as f:
            return f.get_tensor(key)
    err=[]
    for i,prefix in enumerate(prefixes):
        aa=weight(prefix+"A_log").float().reshape(2,24)
        db=weight(prefix+"dt_bias").bfloat16().reshape(2,24)
        c=bench.fixture(2,109+i)
        for rank in (0,1):
            c.alog.copy_(aa[rank])
            c.dt.copy_(db[rank])
            bench.reset(c)
            target=bench.update(c,bench.packed_front(c),"aiter_triton_packed").clone()
            expected=c.snapshot.clone()
            for arm in ("own_hip_dense","own_hip_inv_beta"):
                bench.reset(c)
                candidate=bench.update(c,bench.prepare(c,arm),arm)
                eq_out=torch.equal(bench.viewbits(candidate),bench.viewbits(target))
                eq_ssm=torch.equal(bench.viewbits(c.snapshot),bench.viewbits(expected))
                if not (eq_out and eq_ssm):
                    err.append(dict(prefix=prefix,rank=rank,arm=arm,
                                    output=bench.diff(target,candidate),
                                    snapshots=bench.diff(expected,c.snapshot)))
    rec={"model":args.model.name,"layers":len(prefixes),"ranks":2,"batch":2,"seeds":"109 + layer ordinal",
         "fixture":"checkpoint A_log/dt_bias, synthetic projections/conv weights/initial states",
         "arms":["own_hip_dense","own_hip_inv_beta"],"mismatches":err}
    bench.save(args.output,rec)
    print("GATE_WEIGHTS",len(prefixes),2,"rank shards tested; mismatching cases",len(err))
    if err:
        raise SystemExit(1)

if __name__=="__main__":
    main()
