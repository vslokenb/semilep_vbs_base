#!/usr/bin/env python3
"""
Refresh already-existing "_2024" entries in datasets/ that were written with
ad-hoc per-site file URLs and had gone out of sync between the main json and
its _redirector.json companion (stale placeholder xsec=1.0, or stale combined-
flavor xsec left over from before the W/DY flavor split).

Re-derives file lists from DAS using the das_names already recorded in the
main file (trusted, they were already correct) and rewrites both the main
and _redirector variants with consistent metadata, using the same convention
as the rest of the repo:
  - main file:       root://cms-xrd-global.cern.ch/<lfn>
  - redirector file:  root://xrootd-cms.infn.it//<lfn>
"""
import json, os, ast, subprocess, sys

DASGOCLIENT = '/cvmfs/cms.cern.ch/common/dasgoclient'
DATASETS_DIR = '/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3/datasets'

GLOBAL_PREFIX = 'root://cms-xrd-global.cern.ch/'
REDIRECTOR_PREFIX = 'root://xrootd-cms.infn.it//'

FILES_TO_REFRESH = [
    'WtoMuNu-2Jets_Bin-0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoMuNu-2Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoENu-2Jets_Bin-0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoENu-2Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoTauNu-2Jets_Bin-0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoTauNu-2Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2Mu-2Jets_Bin-0J-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2Mu-2Jets_Bin-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2E-2Jets_Bin-0J-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2E-2Jets_Bin-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2Tau-2Jets_Bin-0J-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2Tau-2Jets_Bin-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8.json',
    'WtoLNu-2Jets_Bin-1J-PTLNu-40to100_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_Bin-1J-PTLNu-100to200_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_Bin-1J-PTLNu-200to400_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_Bin-1J-PTLNu-400to600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_Bin-1J-PTLNu-600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_Bin-2J-PTLNu-40to100_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_Bin-2J-PTLNu-100to200_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_Bin-2J-PTLNu-200to400_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_Bin-2J-PTLNu-400to600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_Bin-2J-PTLNu-600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_Bin-1J-MLL-50-PTLL-40to100_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_Bin-1J-MLL-50-PTLL-100to200_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_Bin-1J-MLL-50-PTLL-200to400_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_Bin-1J-MLL-50-PTLL-400to600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_Bin-1J-MLL-50-PTLL-600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_Bin-2J-MLL-50-PTLL-40to100_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_Bin-2J-MLL-50-PTLL-100to200_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_Bin-2J-MLL-50-PTLL-200to400_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_Bin-2J-MLL-50-PTLL-400to600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_Bin-2J-MLL-50-PTLL-600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
]


def das_env():
    env = dict(os.environ)
    env['KRB5CCNAME'] = f"FILE:{os.environ.get('XDG_RUNTIME_DIR', '/tmp')}/krb5cc"
    return env


def query_files(das_name):
    r = subprocess.run(
        [DASGOCLIENT, '--query', f'file dataset={das_name}', '--limit', '0'],
        capture_output=True, text=True, env=das_env(), timeout=300
    )
    if r.returncode != 0 or not r.stdout.strip():
        print(f'    WARNING: no files for {das_name}: {r.stderr.strip()[:200]}')
        return []
    return sorted(l.strip() for l in r.stdout.strip().split('\n') if l.strip())


def query_summary(das_name):
    r = subprocess.run(
        [DASGOCLIENT, '--query', f'summary dataset={das_name}', '--limit', '0'],
        capture_output=True, text=True, env=das_env(), timeout=120
    )
    if r.returncode != 0:
        return None
    try:
        data = json.loads(r.stdout.strip())
        return data[0] if data else None
    except Exception:
        return None


def process(fname):
    path = os.path.join(DATASETS_DIR, fname)
    rpath = path.replace('.json', '_redirector.json')
    with open(path) as f:
        data = json.load(f)
    rdata = json.load(open(rpath)) if os.path.exists(rpath) else {}

    for key, entry in list(data.items()):
        if not key.endswith('_2024'):
            continue
        meta = entry['metadata']
        das_names = ast.literal_eval(meta['das_names'])
        print(f'\n=== {fname} [{key}] ===')

        all_lfns = []
        total_nevents = 0
        total_size = 0
        for das_name in das_names:
            lfns = query_files(das_name)
            print(f'    {das_name} -> {len(lfns)} files')
            all_lfns.extend(lfns)
            summary = query_summary(das_name)
            if summary:
                total_nevents += summary.get('nevents', 0)
                total_size += summary.get('file_size', 0)
        all_lfns = sorted(set(all_lfns))
        if not all_lfns:
            print('  SKIP (no files found), leaving as-is')
            continue

        meta['nevents'] = str(total_nevents)
        meta['size'] = str(total_size)
        entry['files'] = [GLOBAL_PREFIX + lfn for lfn in all_lfns]

        rdata.setdefault(key, {})
        rdata[key]['metadata'] = dict(meta)
        rdata[key]['files'] = [REDIRECTOR_PREFIX + lfn for lfn in all_lfns]
        print(f'  {len(all_lfns)} files -> {fname} (+ redirector), xsec={meta["xsec"]}')

    with open(path, 'w') as f:
        json.dump(data, f, indent=4)
        f.write('\n')
    with open(rpath, 'w') as f:
        json.dump(rdata, f, indent=4)
        f.write('\n')


def main():
    only = sys.argv[1:]
    for fname in FILES_TO_REFRESH:
        if only and fname not in only:
            continue
        try:
            process(fname)
        except Exception as e:
            print(f'FATAL on {fname}: {e}', file=sys.stderr)
            import traceback; traceback.print_exc()


if __name__ == '__main__':
    main()
