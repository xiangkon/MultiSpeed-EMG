"""Run the frozen Stage V development protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from src.ultra_speed_decoding import stage5_data as data
from src.ultra_speed_decoding.stage5_training import fit


def jobs(run, cache, names, parallel, **settings):
    failed = []
    with ProcessPoolExecutor(max_workers=parallel) as pool:
        tasks = {pool.submit(fit,run,cache,m,p,s,**settings):(m,p,s)
                 for m,p,s in product(names,data.CFG['subjects'],data.CFG['seeds'])
                 if not data.prior.completed(run/'fits'/m/p/f'seed_{s}')}
        for task in as_completed(tasks):
            model, person, seed = tasks[task]
            try:
                task.result()
            except Exception:
                error = traceback.format_exc()
                failed.append(dict(model=model,subject=person,seed=seed,error=error))
                print(error,flush=True)
    if failed:
        history = run/'errors'
        history.mkdir(exist_ok=True)
        data.prior.save(history/(data.prior.stamp().replace(':','')+'.csv'),failed)
    return failed


def prepare(run, cache, smoke_dir, names, *, candidate=False):
    run.mkdir(parents=True)
    data.prior.setup('cuda')
    shutil.copy2(data.CONFIG,run/'frozen_protocol.json')
    paths = [Path(__file__),data.CONFIG,*Path(data.__file__).parent.glob('stage5*.py')]
    if candidate:
        paths.append(Path(data.__file__).with_name('raw_sat.py'))
    data.prior.atomic_json(run/'manifest.json',dict(protocol=data.CFG,started=data.prior.stamp(),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=data.ROOT,text=True).strip(),
        code={str(p.relative_to(data.ROOT)):data.prior.sha256(p) for p in paths},
        python=platform.python_version(),torch=str(data.prior.torch.__version__),
        gpu=data.prior.torch.cuda.get_device_name(),testing='frozen excluded',models=names,
        planned_fixed_fits=len(names)*len(data.CFG['subjects'])*len(data.CFG['seeds'])))
    data.prepare(run,cache)
    shutil.copytree(run/'plans',smoke_dir/'plans')
    records = [fit(smoke_dir,cache,name,'P03',0,steps=3) for name in names]
    data.prior.atomic_json(run/'smoke.json',dict(ok=True,instances=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--parallel',type=int,default=3,choices=range(1,7))
    parser.add_argument('--phase',choices=('fixed','features','metrics','analysis','summary','all','raw-sat'),default='all')
    args = parser.parse_args()
    if Path(args.run_id).name!=args.run_id:
        parser.error('run_id must be one directory name')
    run = data.OUTPUT/args.run_id
    if args.phase=='summary':
        from src.ultra_speed_decoding.stage5_summary import finish
        finish(run)
        return
    with tempfile.TemporaryDirectory(prefix='emg_stage5_') as location:
        cache = Path(location)/'cache'
        cache.mkdir()
        if args.phase=='raw-sat':
            names = ['RawSAT']
            prepare(run,cache,Path(location)/'smoke',names,candidate=True)
            failures = jobs(run,cache,names,args.parallel)
            data.prior.atomic_json(run/'fixed_status.json',dict(failed=len(failures),
                expected=len(data.CFG['subjects'])*len(data.CFG['seeds']),end=data.prior.stamp()))
        if args.phase in ('fixed','all'):
            fixed = data.CFG['fixed_training']
            prepare(run,cache,Path(location)/'smoke',fixed)
            failures = jobs(run,cache,fixed[-2:],args.parallel)
            failures += jobs(run,cache,fixed[:-2],args.parallel)
            data.prior.atomic_json(run/'fixed_status.json',dict(failed=len(failures),expected=96,end=data.prior.stamp()))
        if args.phase=='features':
            from src.ultra_speed_decoding.stage5_evaluation import features
            data.prepare(run,cache,refresh=True)
            features(run,cache)
        if args.phase in ('metrics','analysis','all'):
            from src.ultra_speed_decoding.stage5_evaluation import evaluate
            if args.phase!='all':
                data.prepare(run,cache,refresh=True)
            evaluate(run,cache,args.parallel,jobs,include_features=args.phase!='metrics')
        if args.phase in ('analysis','all'):
            from src.ultra_speed_decoding.stage5_summary import finish
            finish(run)


if __name__=='__main__':
    main()
