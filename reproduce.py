import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Reproduce the paper in an isolated directory. No network access is used.')
    parser.add_argument('--full',action='store_true',help='regenerate numerical inputs, tests, timings and figures from scratch')
    parser.add_argument('--figures',action='store_true',help='draw figures from the archived results')
    parser.add_argument('--scan',action='store_true',help='repeat the two-sided prefix analysis')
    parser.add_argument('--timing',action='store_true',help='repeat the timing study')
    parser.add_argument('--out',type=Path,help='new output directory, which must not already exist')
    args=parser.parse_args()
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('Enable Python assertions to run the tests.')
    if args.out:
        dest=args.out.resolve()
        dest.mkdir(parents=True,exist_ok=False)
    else:
        dest=Path(tempfile.mkdtemp(prefix='hermite-',dir=ROOT))
    print('Output directory:',dest,flush=True)
    for sub in ['src','tests','plots']:
        shutil.copytree(ROOT/sub,dest/sub,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    if not args.full:
        for sub in ['data','results']:
            shutil.copytree(ROOT/sub,dest/sub)
    for sub in ['checks','figures','data/csv','results']:
        (dest/sub).mkdir(exist_ok=True,parents=True)
    env=os.environ.copy()
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[k]='1'
    env.update(MPLCONFIGDIR=str(dest/'cache'),PYTHONUTF8='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')

    def run(path):
        print('Running',path,flush=True)
        subprocess.run([sys.executable,str(dest/path)],env=env,cwd=dest,check=True)

    if args.full:
        for name in ('compute_study','extra_checks','geometry_study','compute_physical_figures',
                     'compute_observable_maps','compute_controlled_study','verify_controlled',
                     'compute_revision','continuous_dispersion','run_interval_study'):
            run('src/'+name+'.py')
    run('src/verify_interval_method.py')
    if args.scan or args.full:
        run('src/prefix_test.py')
    if args.timing or args.full:
        run('src/benchmark.py')
    run('tests/test_paper.py')
    run('src/export_tables.py')
    if args.figures or args.full:
        for name in ('plot_transport','plot_revision','plot_bounds'):
            run('plots/'+name+'.py')
    print('Completed:',dest,flush=True)


if __name__ == '__main__':
    main()


