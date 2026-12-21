"""Stage III follow-up. Reuse audited data and controls in place."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import platform

from .scale_data import OUT, SPEC, PEOPLE, OLD, plan_file, atomic_json, read_json, sha256
from .scale_training import run_fit, model_for, state_hash, torch
from .mapping_stage2 import exclusive, completed


def main():
    source = OUT/'20261217_150742'
    name = 'M2+L4'
    jobs = [(person,seed) for seed in (0,1) for person in PEOPLE]
    with exclusive(OUT):
        audit = read_json(source/'audit.json')
        assert audit['spec']==SPEC and audit['archive_sha256']==sha256(OLD/'manifest.json')
        for path,h in audit['files'].items():
            assert sha256(source/path)==h
        for person,seed in jobs:
            meta = read_json(source/person/'meta.json')
            model,count = model_for(name,meta,person,seed)
            for control in ('M2','L4-Base'):
                ref = completed(source/control/person/f'seed_{seed}')
                assert ref['steps']==5000 and ref['plan']=='E'
                assert ref['plan_sha256']==sha256(plan_file(OLD,person,seed))
                if control=='M2':
                    assert ref['initial']==state_hash(model.state_dict()) and count==ref['parameters']
        with TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=1) as pool:
            pool.submit(run_fit,source,Path(tmp),name,*jobs[0],3).result()
        root = OUT/datetime.now().strftime('m2_l4_v1_%Y%m%d_%H%M%S')
        root.mkdir()
        print(root,flush=True)
        code = [Path(__file__),Path(__file__).with_name('scale_training.py'),Path(__file__).with_name('scale_data.py')]
        atomic_json(root/'manifest.json',dict(source=source.name,audit=sha256(source/'audit.json'),
                    model=name,architecture='M2',loss='L4-Base',subjects=PEOPLE,seeds=[0,1],
                    training=audit['base']['training'],parallel=SPEC['parallel'],python=platform.python_version(),
                    torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                    code={p.name:sha256(p) for p in code}))
        try:
            with ProcessPoolExecutor(max_workers=SPEC['parallel']) as pool:
                tasks = [pool.submit(run_fit,source,root,name,p,s,SPEC['steps']) for p,s in jobs]
                for task in tasks:
                    info = task.result()
                    ref = completed(source/'M2'/info['subject']/f"seed_{info['seed']}")
                    assert all(info[k]==ref[k] for k in ('steps','parameters','initial','plan','plan_sha256'))
        except BaseException as error:
            atomic_json(root/'failure.json',dict(error=str(error),time=datetime.now().isoformat()))
            raise
        print('Completed',root,flush=True)


if __name__=='__main__':
    main()
