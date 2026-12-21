"""Run stage III smoke tests and mutually exclusive training queues."""
import argparse
import os
import platform
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from .scale_data import OUT, SPEC, PEOPLE, OLD, prepare, atomic_json, read_json, sha256
from .scale_training import run_fit, torch
from .mapping_stage2 import exclusive, completed


def queue(run,root,group,smoke):
    jobs = [(run,root,n,p,s,3 if smoke else SPEC['steps']) for n in SPEC[group]
            for s in ((0,) if smoke else (0,1)) for p in (PEOPLE[:1] if smoke else PEOPLE)
            if not completed(root/n/p/f'seed_{s}')]
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=1 if group=='exclusive' else SPEC['parallel']) as pool:
        futures = [pool.submit(run_fit,*args) for args in jobs]
        for future in futures:
            future.result()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',default=datetime.now().strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run = OUT/args.run
    OUT.mkdir(parents=True,exist_ok=True)
    with exclusive(OUT):
        if not run.exists():
            run.mkdir()
            prepare(run)
        audit = read_json(run/'audit.json')
        assert audit['spec']==SPEC and audit['archive_sha256']==sha256(OLD/'manifest.json')
        for path,h in audit['files'].items():
            assert sha256(run/path)==h
        with tempfile.TemporaryDirectory() as tmp:
            for group in ('standard','exclusive'):
                queue(run,Path(tmp),group,True)
        if args.smoke:
            return
        manifest = dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
                        gpu=torch.cuda.get_device_name(),spec=SPEC,subjects=PEOPLE,seeds=[0,1],
                        code={p.name:sha256(p) for p in Path(__file__).parent.glob('scale_*.py') if p.name!='scale_evaluation.py'})
        if (run/'manifest.json').exists():
            assert manifest==read_json(run/'manifest.json')
        else:
            atomic_json(run/'manifest.json',manifest)
        try:
            for group in ('standard','exclusive'):
                queue(run,run,group,False)
        except BaseException as exc:
            atomic_json(run/'failure.json',dict(error=str(exc),time=datetime.now().isoformat()))
            raise
        print('Completed',run,flush=True)


if __name__=='__main__':
    main()
