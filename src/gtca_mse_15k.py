"""Fit only GTCA mixed MSE using the same 15k batches as L11."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from src.gtca_15k import (ROOT,CONFIG,SPEC,u,protocol,inputs,location,model,scaler,
                          sampling,array_hash,fit)

BASE = ROOT/'outputs/gtca_15k/gtca_direct_15k_v1_20261226'


def train(run):
    torch.set_num_threads(1)
    datasets = {name:protocol(name) for name in SPEC['mixed_runs']}
    configs = {n:d[2] for n,d in datasets.items()}
    assert configs==u.read_json(BASE/'manifest.json')['configs']
    files = [CONFIG,Path(__file__),ROOT/'scripts/gtca_mse_15k.py',BASE/'manifest.json',
             BASE/'evaluation.json',BASE/'metrics.csv',ROOT/'src/gtca_15k.py',
             ROOT/'src/ultra_speed_decoding/l11_budget.py',ROOT/'src/gtca_shared_training.py',
             ROOT/'src/ultra_speed_decoding/gtca_net.py']
    record = dict(method='gtca_mixed_mse_15k_v1',configs=configs,device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),hashes={p.relative_to(ROOT).as_posix():u.sha256(p) for p in files})
    run.mkdir(parents=True,exist_ok=True)
    manifest = run/'manifest.json'
    if manifest.exists():
        if record!=u.read_json(manifest) or (run/'evaluation.json').exists():
            raise ValueError('Changed or completed study')
    else:
        u.write_json(manifest,record)
    for name,(_,old,cfg,speeds) in datasets.items():
        torch.use_deterministic_algorithms(name=='ultra')
        for s in cfg['subjects']:
            data = inputs(name,old,cfg,s,['train','val'])
            mean,scale = scaler(data['train'],speeds,'x')
            folder = run/name/'fits'/s
            folder.mkdir(parents=True,exist_ok=True)
            for k in cfg['seeds']:
                path = folder/f'MSE_{k}.pt'
                if path.exists():
                    continue
                prefix,digest = sampling(data,speeds,cfg,k)
                prior = torch.load(location(BASE,name,s,'gtca','mixed',k),map_location='cpu',weights_only=True)
                assert prior['schedule_sha256']==digest
                plan = (prefix,array_hash(prefix),mean,scale)
                saved = fit(data,plan,None,dict(cfg,model='gtca'),k,'MSE',[15000],speeds=speeds,
                            mse_model=lambda:model('gtca'))
                assert saved['schedule_sha256']==digest
                saved.update(subject=s,model='gtca',condition='mixed',mean=torch.from_numpy(mean),scale=torch.from_numpy(scale))
                with TemporaryDirectory(dir=folder) as tmp:
                    temp = Path(tmp)/path.name
                    torch.save(saved,temp)
                    temp.rename(path)
            print(name,s,flush=True)
