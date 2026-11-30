"""Exact Log4 replay and Conv commit with Triton and explicit Gluon layouts."""
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from hip16.gdn_log4_native import _commit_conv


@triton.jit
def _replay(Live, K, Delta, Gamma, Slots, Last, Ids, Tracks, Window, History,
            BATCH: tl.constexpr, CAP: tl.constexpr, SCRATCH: tl.constexpr,
            S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
            ROWS: tl.constexpr, TRACK: tl.constexpr, FUSED: tl.constexpr):
    tile, layer_req = tl.program_id(0), tl.program_id(1)
    req, layer = layer_req % BATCH, (layer_req // BATCH).to(tl.int64)
    live = tl.load(Slots + req).to(tl.int64)
    last = tl.load(Last + req).to(tl.int32)
    if live < 0 or live >= CAP or last < 0 or last >= 4:
        return
    dst, tracked = tl.full((), 0, tl.int64), tl.full((), -1, tl.int32)
    if TRACK:
        dst = tl.load(Ids + req).to(tl.int64)
        tracked = tl.load(Tracks + req).to(tl.int32)
        tracked = tl.where((dst >= 0) & (dst < CAP) & (tracked <= last), tracked, -1)
    scratch = layer * SCRATCH + req
    tiles: tl.constexpr = 128 // ROWS
    if FUSED:
        if tile >= tiles * 24:
            ch = (tile - tiles * 24) * 256 + tl.arange(0, 256)
            window = Window + (scratch * 5120 + ch) * 6
            history = History + layer * S0 + ch * S2
            for i in tl.static_range(3):
                tl.store(history + live * S1 + i * S3, tl.load(window + last + i))
            if tracked >= 0:
                for i in tl.static_range(3):
                    tl.store(history + dst * S1 + i * S3, tl.load(window + tracked + i))
            return
    head, block = tile // tiles, tile % tiles
    rows = block * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 128)
    local = head * 16384 + rows[:, None] * 128 + cols[None, :]
    base = Live + layer * CAP * 393216 + local
    target = base + live * 393216
    state = tl.load(target)
    for step in range(last + 1):
        t = scratch * 4 + step
        key = tl.load(K + (t * 8 + head // 3) * 128 + cols)
        delta = tl.load(Delta + (t * 24 + head) * 128 + rows)
        decay = tl.load(Gamma + t * 24 + head)
        state = tl.fma(key[None, :], delta[:, None], state * decay)
        if TRACK:
            if step == tracked:
                tl.store(base + dst * 393216, state)
    tl.store(target, state)


@gluon.jit
def _replay_explicit(Live, K, Delta, Gamma, Slots, Last, Ids, Tracks, Window, History,
                     BATCH: gl.constexpr, CAP: gl.constexpr, SCRATCH: gl.constexpr,
                     S0: gl.constexpr, S1: gl.constexpr, S2: gl.constexpr, S3: gl.constexpr,
                     ROWS: gl.constexpr, TRACK: gl.constexpr, FUSED: gl.constexpr,
                     WAVES: gl.constexpr):
    state_layout: gl.constexpr = gl.BlockedLayout([1, 4], [2, 32], [WAVES, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, state_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, state_layout)
    conv_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WAVES], [0])
    tile, layer_req = gl.program_id(0), gl.program_id(1)
    req, layer = layer_req % BATCH, (layer_req // BATCH).to(gl.int64)
    live = gl.load(Slots + req).to(gl.int64)
    last = gl.load(Last + req).to(gl.int32)
    if live < 0 or live >= CAP or last < 0 or last >= 4:
        return
    dst, tracked = gl.full((), 0, gl.int64), gl.full((), -1, gl.int32)
    if TRACK:
        dst = gl.load(Ids + req).to(gl.int64)
        tracked = gl.load(Tracks + req).to(gl.int32)
        tracked = gl.where((dst >= 0) & (dst < CAP) & (tracked <= last), tracked, -1)
    scratch = layer * SCRATCH + req
    tiles: gl.constexpr = 128 // ROWS
    if FUSED:
        if tile >= tiles * 24:
            ch = (tile - tiles * 24) * 256 + gl.arange(0, 256, layout=conv_layout)
            window = Window + (scratch * 5120 + ch) * 6
            history = History + layer * S0 + ch * S2
            for i in gl.static_range(3):
                gl.store(history + live * S1 + i * S3, gl.load(window + last + i))
            if tracked >= 0:
                for i in gl.static_range(3):
                    gl.store(history + dst * S1 + i * S3, gl.load(window + tracked + i))
            return
    head, block = tile // tiles, tile % tiles
    rows = block * ROWS + gl.arange(0, ROWS, layout=row_layout)
    cols = gl.arange(0, 128, layout=col_layout)
    local = head * 16384 + rows[:, None] * 128 + cols[None, :]
    base = Live + layer * CAP * 393216 + local
    target = base + live * 393216
    state = gl.load(target)
    for step in range(last + 1):
        t = scratch * 4 + step
        key = gl.load(K + (t * 8 + head // 3) * 128 + cols)
        delta = gl.load(Delta + (t * 24 + head) * 128 + rows)
        decay = gl.load(Gamma + t * 24 + head)
        state = gl.fma(key[None, :], delta[:, None], state * decay)
        if TRACK:
            if step == tracked:
                gl.store(base + dst * 393216, state)
    gl.store(target, state)


def launch(pool, fixture, arm, stage, track=True, *, disable_radix_cache=False):
    """Replay accepted tokens, optionally saving a Radix checkpoint."""
    if fixture.batch == 0:
        return None
    kind, rows, waves = arm.split('-')
    rows, waves = int(rows), int(waves)
    fused = kind.startswith('f')
    explicit = kind.endswith('g')
    state, hist = pool.mamba_cache.temporal, pool.mamba_cache.conv[0]
    layers, capacity = state.shape[:2]
    scratch = pool.log4_k.shape[1]
    ids = steps = None
    if track and not disable_radix_cache:
        ids = getattr(fixture, "track", None)
        steps = getattr(fixture, "track_steps", None)
    track_checkpoint = ids is not None and steps is not None
    if not track_checkpoint:
        # Keep the Triton pointer signature while specializing out checkpoint IO.
        ids, steps = fixture.live, fixture.last
    grid = (24 * (128 // rows) + (20 if fused else 0), layers * fixture.batch)
    args = (state, pool.log4_k, pool.log4_delta, pool.log4_decay,
            fixture.live, fixture.last, ids, steps, pool.log4_conv, hist,
            fixture.batch, capacity, scratch, *hist.stride(), rows, track_checkpoint, fused)
    options = dict(num_warps=waves, num_stages=1, enable_fp_fusion=False)
    if explicit:
        kernel = _replay_explicit[grid](*args, waves, **options)
    else:
        kernel = _replay[grid](*args, **options)
    if stage != 'ssm' and not fused:
        _commit_conv[(fixture.batch, 20, layers)](
            pool.log4_conv, hist, fixture.live, fixture.last, ids, steps, *hist.stride(),
            capacity, scratch, track_checkpoint, 256)
    return kernel
