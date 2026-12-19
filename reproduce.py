"""Single CPU entry for the grouped adsorption study."""
from pathlib import Path
import argparse, hashlib, os, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parent

def integrity():
    manifest = ROOT/'MANIFEST.sha256'
    allowed = set()
    for line in manifest.read_text('utf8').splitlines():
        want, name = line.split('  ',1)
        f = ROOT/name
        if not f.resolve().is_relative_to(ROOT) or f.is_symlink() or name in allowed:
            raise ValueError(name)
        allowed.add(name)
        if hashlib.sha256(f.read_bytes()).hexdigest()!=want:
            raise ValueError('Integrity check failed for '+name)
    actual = {f.relative_to(ROOT).as_posix() for f in ROOT.rglob('*') if f.is_file()
              and f!=manifest and f.relative_to(ROOT).parts[0] not in ('output','.git','.venv')}
    if actual!=allowed:
        raise ValueError('Unexpected files '+str(actual^allowed))
    print('Verified',len(allowed),'files',flush=True)

def run(name):
    subprocess.run([sys.executable,'-B',str(ROOT/name)],cwd=ROOT,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--level',type=int,choices=[1,2,3],required=True)
    level=p.parse_args().level
    integrity()
    if shutil.disk_usage(ROOT).free < 16*2**30:
        raise OSError('Disk reserve')
    cache=ROOT/'output/cache'
    cache.mkdir(exist_ok=True,parents=True)
    for k in 'TMP TEMP TMPDIR MPLCONFIGDIR XDG_CACHE_HOME TORCH_HOME'.split():
        os.environ[k]=str(cache)
    for k in 'OMP_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS OPENBLAS_NUM_THREADS LOKY_MAX_CPU_COUNT'.split():
        os.environ[k]='1'
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='-1',MPLBACKEND='Agg')
    if level==3:
        run('experiments/retrain.py')
        os.environ['HUMID_ADSORPTION_REFIT']='1'
    if level in (1,3):
        run('statistics/verify.py')
        run('evaluation/screening.py')
        run('evaluation/topology.py')
    if level in (2,3):
        run('figures/plot.py')
        run('tables/render.py')
        run('evaluation/render_check.py')
    integrity()
    print('PASS level',level)
if __name__=='__main__':
    main()
