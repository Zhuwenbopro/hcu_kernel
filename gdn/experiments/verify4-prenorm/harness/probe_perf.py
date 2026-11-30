"""Eager BS32 VERIFY dispatches for hardware counts."""
import argparse
import torch
import bench

p=argparse.ArgumentParser()
p.add_argument('arm')
p.add_argument('--batch',type=int,default=32)
p.add_argument('--iterations',type=int,default=5)
args=p.parse_args()
assert torch.cuda.device_count()==1
f=bench.fixture(args.batch,1,37)
pool=bench.make_pool(f)
s=bench.layer_state(pool,0)
inp=f.inputs[0]
arm=False if args.arm=='hip16' else args.arm
front=bench.prepare(f,s,inp,arm)
torch.cuda.synchronize()
for i in range(args.iterations):
    result=bench.update(f,s,inp,front,arm)
torch.cuda.synchronize()
print(args.arm, args.batch, result.shape)
