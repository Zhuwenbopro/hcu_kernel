"""Screen bitwise-correct Triton tile and wave configurations."""
import argparse
import gc
import json
from pathlib import Path
import random
import traceback

import torch
import bench

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--arms', required=True)
    cli.add_argument('--tag', required=True)
    args = cli.parse_args()
    arms = args.arms.split(',')
    result_dir = Path('results')/args.tag
    result_dir.mkdir(parents=True, exist_ok=True)
    passed = []
    for arm in arms:
        path = result_dir/f'{arm}-bitwise.json'
        try:
            bench.verify_cases(path, arm, True)
            passed.append(arm)
            print('PASS', arm, flush=True)
        except (SystemExit, Exception):
            (result_dir/f'{arm}-failure.txt').write_text(traceback.format_exc())
            print('FAIL', arm, flush=True)
            traceback.print_exc()
        gc.collect()
    (result_dir/'passed.json').write_text(json.dumps(passed, indent=2)+'\n')
    if not passed:
        return
    bench.ARMS = ('hip32', *passed)
    bench.STAGES = ('verify',)
    records = []
    for batch in (1, 8, 16, 32, 48):
        per_arm = bench.timed_batch(batch, 37, 7, 5, 3, random.Random(701+batch))['verify']
        records.append(dict(batch=batch, arms=per_arm))
        print('SCREEN', batch, {name:round(values['median_us'],3) for name,values in per_arm.items()}, flush=True)
        (result_dir/'screen.json').write_text(json.dumps(records, indent=2)+'\n')
        gc.collect()

if __name__ == '__main__':
    main()
