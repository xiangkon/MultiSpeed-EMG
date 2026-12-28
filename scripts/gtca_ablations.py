"""Run or resume the default GTCA ablations, optionally after another local GPU job."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def predecessor_ready(folder):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'))
    expected = [folder/d/'fits'/s/f'{g}_{k}.pt'
                for d,c in manifest['configs'].items() for s in c['subjects']
                for g in manifest['spec']['codes'] for k in c['seeds']]
    return bool(expected) and all(p.is_file() and p.stat().st_size > 0 for p in expected)


def wait_for_gpu(folder, pid):
    if pid:
        subprocess.run(['powershell.exe','-NoProfile','-Command',
                        f'Wait-Process -Id {int(pid)} -ErrorAction SilentlyContinue'], check=False)
    idle = 0
    while idle < 3:
        if idle:
            time.sleep(15)
        processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name',
                                              '--format=csv,noheader'], encoding='utf-8', errors='replace')
        usage = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu',
                                          '--format=csv,noheader,nounits'], text=True).strip()
        busy = any('python' in line.lower() or (pid and line.startswith(str(pid)+',')) for line in processes.splitlines())
        if not busy and usage.isdigit() and int(usage) < 60 and predecessor_ready(folder):
            idle += 1
        else:
            idle = 0
            time.sleep(30)


def execute(args, run):
    if args.phase == 'all' and args.after:
        wait_for_gpu(args.after.resolve(), args.pid)
    from src.gtca_ablations import train
    from src.gtca_ablation_evaluation import evaluate, publish
    if not (run/'evaluation.json').exists():
        if args.phase == 'all':
            train(run)
        if args.phase != 'report':
            evaluate(run)
    publish(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('phase', choices=['all','evaluate','report'])
    parser.add_argument('--after', type=Path, help='Wait for a Pyramid run directory to contain its full training grid')
    parser.add_argument('--pid', type=int, help='Also wait for this job to exit')
    args = parser.parse_args()
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in ('.','..'):
        parser.error('Use a standalone run name')
    if args.pid and not args.after:
        parser.error('--pid requires --after')
    run = ROOT/'outputs/gtca_ablations'/args.run_id
    if args.phase == 'report' and not run.exists():
        archived = ROOT/'outputs/gtca_l13_ablations'/args.run_id
        if (archived/'evaluation.json').is_file():
            run = archived
    # A Windows file handle prevents two processes from resuming the same run.
    import msvcrt
    lock = Path(tempfile.gettempdir())/('gtca_ablations_'+args.run_id+'.lock')
    with open(lock, 'a+b', opener=lambda path,flags: os.open(path,flags | os.O_TEMPORARY)) as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            execute(args, run)
        except Exception:
            # Preserve the cause if the scheduler has no attached terminal.
            if not sys.stderr or not sys.stderr.isatty():
                run.mkdir(exist_ok=True, parents=True)
                with (run/'failure.txt').open('a', encoding='utf-8') as stream:
                    traceback.print_exc(file=stream)
            raise
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
