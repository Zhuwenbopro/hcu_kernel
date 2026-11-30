"""Compare the archived Log4 loop with front-end FP32 Q/K normalization."""
import argparse
import gc
import json
from pathlib import Path
import random
import statistics
from types import SimpleNamespace as NS

import torch
from hip16 import gdn_log4_front as old_front, gdn_log4_native as old_native
from hip32 import gdn_log4_native as new_native

BFloat, Float = torch.bfloat16, torch.float32
WIDTH, D, QH, VH, STEPS = 5120, 128, 8, 24, 4
CAPACITY, SCRATCH = 101, 49
STAGES = ('verify', 'chain', 'chain_commit')
ARMS = ('hip32',)

def random_tensor(shape, dtype=BFloat, scale=1.0):
    return torch.randn(shape, device='cuda', dtype=dtype).mul_(scale)

def fixture(batch, layers, seed, pad=False, i64=False, edge=False):
    torch.manual_seed(seed)
    dtype = torch.int64 if i64 else torch.int32
    index = torch.arange(batch, device='cuda', dtype=dtype)
    live = (torch.randperm(48, device='cuda')[:batch]+1).to(dtype)
    track = (torch.randperm(48, device='cuda')[:batch]+51).to(dtype)
    last = (index + seed) % STEPS
    track_steps = last // 2
    track[index % 3 == 2] = -1
    if pad:
        live[-1] = -1
        last[-1] = -1
        track[-1] = -1
    initial = random_tensor((layers, CAPACITY, VH, D, D), Float, 0.03)
    history = random_tensor((layers, CAPACITY, WIDTH, 3))
    inputs = []
    for i in range(layers):
        inputs.append(NS(x=random_tensor((batch * STEPS, WIDTH + VH * D)),
                         ba=random_tensor((batch * STEPS, 2 * VH)),
                         weight=random_tensor((WIDTH, STEPS), BFloat, 0.4),
                         A_log=random_tensor((VH,), Float, 0.18),
                         dt_bias=random_tensor((VH,), Float if i % 2 else BFloat, 0.18)))
    if edge:
        gates = [-100.0, -30.0, -20.0, -1.0, 0.0, 1.0, 19.875, 20.0, 20.125, 25.0, 100.0]
        for inp in inputs:
            inp.ba[:4, VH:VH+len(gates)] = torch.tensor(gates, device='cuda', dtype=BFloat)
            inp.dt_bias[:len(gates)] = 0
    return NS(batch=batch, live=live, last=last, track=track, track_steps=track_steps,
              initial=initial, history=history, inputs=inputs)

def make_pool(f, sentinel=False):
    layers = len(f.inputs)
    def temp(shape, dtype):
        t = torch.empty(shape, dtype=dtype, device='cuda')
        return t.fill_(-9) if sentinel else t
    pool = NS(
        mamba_cache=NS(temporal=f.initial.clone(), conv=[f.history.clone()]),
        log4_k=temp((layers, SCRATCH, STEPS, QH, D), Float),
        log4_delta=temp((layers, SCRATCH, STEPS, VH, D), Float),
        log4_decay=temp((layers, SCRATCH, STEPS, VH), Float),
        log4_conv=temp((layers, SCRATCH, WIDTH, 6), BFloat),
    )
    return pool

def layer_state(pool, layer):
    c = pool.log4_conv[layer]
    window = c.as_strided((SCRATCH, STEPS, WIDTH, 3), (WIDTH * 6, 1, 6, 1))
    return NS(temporal=pool.mamba_cache.temporal[layer],
              conv=pool.mamba_cache.conv[0][layer], window=window,
              log4_k=pool.log4_k[layer], log4_delta=pool.log4_delta[layer],
              log4_decay=pool.log4_decay[layer])

def reset(pool, f):
    pool.mamba_cache.temporal.copy_(f.initial)
    pool.mamba_cache.conv[0].copy_(f.history)

def prepare(f, state, inp, candidate):
    args = (inp.x, inp.ba, state.conv, state.window, inp.weight, f.live)
    return old_front.launch(*args, state.log4_k, state.log4_decay, inp.A_log, inp.dt_bias)

def update(f, state, inp, front, candidate):
    if not candidate:
        return old_native.update(front, state, f.live, inp)
    if candidate == 'hip32':
        return new_native.update(front, state, f.live, inp)
    import triton_update
    style, rows, waves = candidate.split('-')
    return triton_update.update(front, state, f.live, int(rows), int(waves), style)

def compare(name, a, b, mismatches):
    if a.shape != b.shape or a.dtype != b.dtype:
        mismatches[name] = [str(a.shape), str(a.dtype), str(b.shape), str(b.dtype)]
        return
    view = torch.int16 if a.dtype == BFloat else torch.int32
    diff = (a.contiguous().view(view) != b.contiguous().view(view)).sum().item()
    if diff:
        mismatches[name] = diff

def verify_cases(output, arm, quick=False):
    cases = [(b, seed, False, False) for b in (1, 7, 16, 31, 32, 48) for seed in (37, 53)]
    cases.extend([(7, 37, True, False), (32, 53, True, False),
                  (1, 37, False, True), (32, 53, False, True)])
    if quick:
        cases = [cases[0], cases[9], cases[13], cases[-1]]
    records = []
    for batch, seed, pad, edge in cases:
        with_checkpoint = batch != 1 or seed != 37
        f = fixture(batch, 2, seed, pad, i64=seed == 53, edge=edge)
        base, candidate = make_pool(f, True), make_pool(f, True)
        mismatches = {}
        valid = (f.live >= 0).repeat_interleave(STEPS)
        for layer, inp in enumerate(f.inputs):
            s0, s1 = layer_state(base, layer), layer_state(candidate, layer)
            ref_front = prepare(f, s0, inp, False)
            got_front = prepare(f, s1, inp, arm)
            for idx, name in enumerate(('q', 'k', 'v', 'z', 'b')):
                x, y = ref_front[idx], got_front[idx]
                if idx < 3:
                    x, y = x[:, valid], y[:, valid]
                compare(f'{layer}-{name}', x, y, mismatches)
            compare(f'{layer}-beta', ref_front[-1], got_front[-1], mismatches)
            assert got_front[5] is None
            y0 = update(f, s0, inp, ref_front, False)
            y1 = update(f, s1, inp, got_front, arm)
            compare(f'{layer}-verify-output', y0[:, valid], y1[:, valid], mismatches)
        for label in ('log4_k', 'log4_delta', 'log4_decay', 'log4_conv'):
            compare(label, getattr(base, label), getattr(candidate, label), mismatches)
        if 'log4_decay' in mismatches:
            where = (base.log4_decay.view(torch.int32) != candidate.log4_decay.view(torch.int32)).nonzero()[:8].tolist()
            for index in where:
                layer, req, step, head = index
                inp = f.inputs[layer]
                gate = inp.ba[req*STEPS+step, VH+head].item()
                print('DECAY_DIFF', index, gate, inp.dt_bias[head].item(), inp.A_log[head].item(),
                      base.log4_decay[tuple(index)].item(), candidate.log4_decay[tuple(index)].item(), flush=True)
        compare('baseline-verify-live', base.mamba_cache.temporal, f.initial, mismatches)
        compare('candidate-verify-live', candidate.mamba_cache.temporal, f.initial, mismatches)
        compare('baseline-verify-conv', base.mamba_cache.conv[0], f.history, mismatches)
        compare('candidate-verify-conv', candidate.mamba_cache.conv[0], f.history, mismatches)
        ids, steps = (f.track, f.track_steps) if with_checkpoint else (None, None)
        old_native.commit(base, f.live, f.last, ids, steps)
        old_native.commit(candidate, f.live, f.last, ids, steps)
        compare('committed-ssm-pool', base.mamba_cache.temporal, candidate.mamba_cache.temporal, mismatches)
        compare('committed-conv-pool', base.mamba_cache.conv[0], candidate.mamba_cache.conv[0], mismatches)
        record = dict(batch=batch, seed=seed, pad=pad, edge=edge, layers=2, with_checkpoint=with_checkpoint,
                      passed=not mismatches, mismatches=mismatches)
        records.append(record)
        output.write_text(json.dumps(records, indent=2)+'\n')
        print('CHECK', record, flush=True)
    if not all(x['passed'] for x in records):
        raise SystemExit('bitwise verification failed')

def make_graph(f, pool, candidate, stage, inner):
    state = layer_state(pool, 0)
    inp = f.inputs[0]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        precomputed = prepare(f, state, inp, candidate) if stage == 'verify' else None
        def run():
            front = precomputed if precomputed is not None else prepare(f, state, inp, candidate)
            if stage == 'front':
                return front
            output = update(f, state, inp, front, candidate)
            if stage == 'chain_commit':
                old_native.commit(pool, f.live, f.last, f.track, f.track_steps)
            return output
        for _ in range(3):
            run()
        stream.synchronize()
        reset(pool, f)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(inner):
                keep = run()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, precomputed, keep

def timed_batch(batch, seed, rounds, repeats, inner, rng):
    f = fixture(batch, 1, seed)
    pools = [make_pool(f) for _ in range(len(ARMS)+1)]
    result = {}
    for stage in STAGES:
        for pool in pools:
            reset(pool, f)
        graphs = [make_graph(f, pool, arm, stage, inner) for pool, arm in zip(pools, (False,)+ARMS, strict=True)]
        for i, (graph, _, _) in enumerate(graphs):
            if stage == 'chain_commit':
                reset(pools[i], f)
            graph.replay()
        torch.cuda.synchronize()
        samples = [[] for _ in graphs]
        order = list(range(len(graphs)))
        for _ in range(rounds):
            rng.shuffle(order)
            for i in order:
                if stage == 'chain_commit':
                    reset(pools[i], f)
                graph = graphs[i][0]
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(repeats):
                    graph.replay()
                end.record()
                end.synchronize()
                samples[i].append(start.elapsed_time(end) * 1000 / (inner * repeats))
        result[stage] = {name:dict(median_us=statistics.median(s), samples_us=s)
                         for name, s in zip(('hip16',)+ARMS, samples, strict=True)}
        del graphs
    return result

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('mode', choices=('verify', 'perf'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--seed', type=int, default=37)
    cli.add_argument('--batches', default='1-48')
    cli.add_argument('--arms', default='hip32')
    cli.add_argument('--stages', default='verify,chain,chain_commit')
    cli.add_argument('--quick', action='store_true')
    cli.add_argument('--reverse', action='store_true')
    cli.add_argument('--rounds', type=int, default=7)
    cli.add_argument('--repeats', type=int, default=5)
    cli.add_argument('--inner', type=int, default=3)
    args = cli.parse_args()
    global ARMS, STAGES
    ARMS = tuple(args.arms.split(','))
    STAGES = tuple(args.stages.split(','))
    assert torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert props.gcnArchName.startswith('gfx936'), props.gcnArchName
    print('ENV', torch.__version__, torch.version.hip, props.gcnArchName, props.name, flush=True)
    if args.mode == 'verify':
        assert len(ARMS) == 1
        verify_cases(args.out, ARMS[0], args.quick)
        return
    batches = []
    for item in args.batches.split(','):
        if '-' in item:
            low, high = map(int, item.split('-'))
            batches.extend(range(low, high+1))
        else:
            batches.append(int(item))
    records = []
    run = dict(seed=args.seed, reverse=args.reverse, rounds=args.rounds, repeats=args.repeats,
               inner=args.inner, device=props.name, arch=props.gcnArchName, records=records)
    rng = random.Random(args.seed)
    for batch in sorted(batches, reverse=args.reverse):
        result = timed_batch(batch, args.seed, args.rounds, args.repeats, args.inner, rng)
        records.append(dict(batch=batch, stages=result))
        args.out.write_text(json.dumps(run, indent=2)+'\n')
        summary = {stage:{arm:round(data['median_us'], 3) for arm, data in arms.items()}
                   for stage, arms in result.items()}
        print('PERF', batch, summary, flush=True)
        gc.collect()

if __name__ == '__main__':
    main()
