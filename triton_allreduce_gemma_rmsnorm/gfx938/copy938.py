"""Measure equal-size, simultaneous HIP copy-engine transfers on both reserved gfx938s."""
import csv
import ctypes
import random
import statistics
from pathlib import Path
import torch

lib = ctypes.CDLL("libamdhip64.so")
ptr = ctypes.c_void_p
idx = ctypes.c_int
amount = ctypes.c_size_t
lib.hipGetErrorName.argtypes = [idx]
lib.hipGetErrorName.restype = ctypes.c_char_p
lib.hipDeviceEnablePeerAccess.argtypes = [idx, ctypes.c_uint]
lib.hipMemcpyPeerAsync.argtypes = [ptr, idx, ptr, idx, amount, ptr]
lib.hipMemcpyAsync.argtypes = [ptr, ptr, amount, idx, ptr]
def check(code):
    if code:
        raise RuntimeError(lib.hipGetErrorName(code).decode())

def main():
    assert torch.cuda.device_count() == 2
    src, dst, streams = [], [], []
    for d in (0,1):
        with torch.cuda.device(d):
            assert torch.cuda.can_device_access_peer(d,1-d)
            code = lib.hipDeviceEnablePeerAccess(1-d,0)
            if code and b"AlreadyEnabled" not in lib.hipGetErrorName(code):
                check(code)
            src.append(torch.full((8192*10240,),d+5,dtype=torch.uint8,device=d))
            dst.append(torch.empty_like(src[-1]))
            streams.append(torch.cuda.Stream(d))
            torch.cuda.synchronize(d)
    repeats = 12
    tasks = [(m,peer,k) for m in (512,2048,8192) for peer in (0,1) for k in range(19)]
    random.Random(98626).shuffle(tasks)
    records = {}
    for m, peer, k in tasks:
        size = m*10240
        ev = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in (0,1)]
        for d in (0,1):
            ev[d][0].record(streams[d])
        for _ in range(repeats):
            for d in (0,1):
                with torch.cuda.device(d):
                    if peer:
                        check(lib.hipMemcpyPeerAsync(dst[d].data_ptr(), d, src[1-d].data_ptr(), 1-d, size, streams[d].cuda_stream))
                    else:
                        check(lib.hipMemcpyAsync(dst[d].data_ptr(), src[d].data_ptr(), size, 3, streams[d].cuda_stream))
        for d in (0,1):
            ev[d][1].record(streams[d])
        for d in (0,1):
            ev[d][1].synchronize()
            assert dst[d][size-1].item() == (1-d if peer else d)+5
        us=max(a.elapsed_time(b) for a,b in ev)*1000/repeats
        records.setdefault((m,peer),[]).append(us)
    output_dir = Path("copyref")
    output_dir.mkdir(exist_ok=True)
    with (output_dir / "by-m.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["M","direction","bytes_each","median_us","GBps_per_direction"])
        for (m,peer),times in sorted(records.items()):
            us=statistics.median(times);gbps=m*10240/(1000*us)
            direction="bidir-peer" if peer else "local-D2D"
            w.writerow([m,direction,m*10240,us,gbps]);print(m,direction,round(us,3),round(gbps,2),flush=True)

if __name__=="__main__":
    main()
