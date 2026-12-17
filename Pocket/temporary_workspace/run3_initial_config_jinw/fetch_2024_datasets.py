#!/usr/bin/env python3
"""
Fetch 2024 (RunIII2024Summer24NanoAODv15) dataset equivalents of the 2022 postEE
samples selected in update_json_from_das.py's ACTIVE_FILES, and write/merge them
into the datasets/ directory json files (main + _redirector variants), following
the existing convention:
  - main file:       root://cms-xrd-global.cern.ch/<lfn>
  - redirector file:  root://xrootd-cms.infn.it//<lfn>
"""
import json, os, subprocess, sys

DASGOCLIENT = '/cvmfs/cms.cern.ch/common/dasgoclient'
DATASETS_DIR = '/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3/datasets'

GLOBAL_PREFIX = 'root://cms-xrd-global.cern.ch/'
REDIRECTOR_PREFIX = 'root://xrootd-cms.infn.it//'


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


def build_entry(sample, das_names, xsec, year='2024'):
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
    metadata = {
        'das_names': str(das_names),
        'sample': sample,
        'year': year,
        'isMC': 'True',
        'xsec': str(xsec),
        'nevents': str(total_nevents),
        'size': str(total_size),
    }
    main_files = [GLOBAL_PREFIX + lfn for lfn in all_lfns]
    redir_files = [REDIRECTOR_PREFIX + lfn for lfn in all_lfns]
    return metadata, main_files, redir_files


def write_entry(fname, key, metadata, files):
    path = os.path.join(DATASETS_DIR, fname)
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    else:
        data = {}
    data[key] = {'metadata': metadata, 'files': files}
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)
        f.write('\n')


def process_job(job):
    fname = job['fname']
    sample = job['sample']
    das_names = job['das_names']
    xsec = job['xsec']
    key = f'{sample}_2024'
    print(f'\n=== {fname} ({sample}) ===')
    metadata, main_files, redir_files = build_entry(sample, das_names, xsec)
    if not main_files:
        print(f'  SKIP (no files found)')
        return
    write_entry(fname, key, metadata, main_files)
    write_entry(fname.replace('.json', '_redirector.json'), key, metadata, redir_files)
    print(f'  Written {len(main_files)} files -> {fname} (+ redirector)')


CAMP = 'RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v'

# ---------------------------------------------------------------------------
# JOBS
# ---------------------------------------------------------------------------
JOBS = []

# --- W flavor-split, missing jet bins (1J, 2J) ---
W_XSEC = {
    ('Mu', '1J'): 3163.5, ('Mu', '2J'): 1172.6,
    ('E', '1J'): 3160.9, ('E', '2J'): 1171.5,
    ('Tau', '1J'): 3164.2, ('Tau', '2J'): 1172.8,
}
for flavor in ['Mu', 'E', 'Tau']:
    for jbin in ['1J', '2J']:
        sample = f'WtoLNu-2Jets_Bin-{jbin}_TuneCP5_13p6TeV_amcatnloFXFX-pythia8'.replace('WtoLNu', f'Wto{flavor}Nu')
        fname = f'{sample}.json'
        das = f'/Wto{flavor}Nu-2Jets_Bin-{jbin}_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'
        JOBS.append(dict(fname=fname, sample=sample, das_names=[das], xsec=W_XSEC[(flavor, jbin)]))

# --- DY flavor-split, missing jet bins (1J, 2J) for MLL-50, and MLL-10to50 (no bins) ---
DY_JET_XSEC = {
    ('Mu', '1J'): 336.99, ('Mu', '2J'): 127.72,
    ('E', '1J'): 337.28, ('E', '2J'): 127.83,
    ('Tau', '1J'): 337.21, ('Tau', '2J'): 127.80,
}
DY_M10_XSEC = {'Mu': 6949.6, 'E': 6955.7, 'Tau': 6954.3}
# actual DAS versions differ from the default v2 for these three
DY_JET_VERSION = {('Mu', '1J'): 1, ('Mu', '2J'): 3, ('E', '1J'): 3}
flavor_tag = {'Mu': '2Mu', 'E': '2E', 'Tau': '2Tau'}
for flavor in ['Mu', 'E', 'Tau']:
    ftag = flavor_tag[flavor]
    for jbin in ['1J', '2J']:
        sample = f'DYto{ftag}-2Jets_Bin-{jbin}-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8'
        fname = f'{sample}.json'
        ver = DY_JET_VERSION.get((flavor, jbin), 2)
        das = f'/DYto{ftag}-2Jets_Bin-{jbin}-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v{ver}/NANOAODSIM'
        JOBS.append(dict(fname=fname, sample=sample, das_names=[das], xsec=DY_JET_XSEC[(flavor, jbin)]))
    sample = f'DYto{ftag}-2Jets_Bin-MLL-10to50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8'
    fname = f'{sample}.json'
    das = f'/DYto{ftag}-2Jets_Bin-MLL-10to50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'
    JOBS.append(dict(fname=fname, sample=sample, das_names=[das], xsec=DY_M10_XSEC[flavor]))

# --- TT (add 2024 to existing 2022 file) ---
JOBS.append(dict(
    fname='TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8.json',
    sample='TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8',
    das_names=['/TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v3/NANOAODSIM'],
    xsec=96.9,
))

# --- Single top t-channel: combine toLNu + to2Q (reconstructs 2022 inclusive-decay sample) ---
JOBS.append(dict(
    fname='TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8.json',
    sample='TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8',
    das_names=[
        '/TbarBQtoLNu-t-channel-4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM',
        '/TbarBQto2Q-t-channel-4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM',
    ],
    xsec=87.2,
))
JOBS.append(dict(
    fname='TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8.json',
    sample='TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8',
    das_names=[
        '/TBbarQtoLNu-t-channel-4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM',
        '/TBbarQto2Q-t-channel-4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM',
    ],
    xsec=145.0,
))

# --- Single top tW: combine to2L2Nu + toLNu2Q (reconstructs 2022 "AtLeastOneLepton" sample) ---
JOBS.append(dict(
    fname='TbarWplus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8.json',
    sample='TbarWplus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8',
    das_names=[
        '/TbarWplusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM',
        '/TbarWplustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM',
    ],
    xsec=24.2,
))
JOBS.append(dict(
    fname='TWminus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8.json',
    sample='TWminus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8',
    das_names=[
        '/TWminusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM',
        '/TWminustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM',
    ],
    xsec=24.2,
))

# --- Single top s-channel (direct 1:1 name match) ---
JOBS.append(dict(
    fname='TBbarto2Q-s-channel_TuneCP5_13p6TeV_powheg-pythia8.json',
    sample='TBbarto2Q-s-channel_TuneCP5_13p6TeV_powheg-pythia8',
    das_names=['/TBbarto2Q-s-channel_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'],
    xsec=2.278,
))
JOBS.append(dict(
    fname='TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8.json',
    sample='TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8',
    das_names=['/TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'],
    xsec=2.278,
))
JOBS.append(dict(
    fname='TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8.json',
    sample='TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8',
    das_names=['/TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'],
    xsec=1.43,
))

# --- Diboson (direct 1:1 name match) ---
JOBS.append(dict(fname='WW_TuneCP5_13p6TeV_pythia8.json', sample='WW_TuneCP5_13p6TeV_pythia8',
                  das_names=['/WW_TuneCP5_13p6TeV_pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'], xsec=80.23))
JOBS.append(dict(fname='WZ_TuneCP5_13p6TeV_pythia8.json', sample='WZ_TuneCP5_13p6TeV_pythia8',
                  das_names=['/WZ_TuneCP5_13p6TeV_pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'], xsec=29.1))
JOBS.append(dict(fname='ZZ_TuneCP5_13p6TeV_pythia8.json', sample='ZZ_TuneCP5_13p6TeV_pythia8',
                  das_names=['/ZZ_TuneCP5_13p6TeV_pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'], xsec=12.75))

# --- Triboson (2024 uses explicit -4F/-5F naming; sample key kept as 2022 name) ---
JOBS.append(dict(fname='WWZ_4F_TuneCP5_13p6TeV_amcatnlo-pythia8.json', sample='WWZ_4F_TuneCP5_13p6TeV_amcatnlo-pythia8',
                  das_names=['/WWZ-4F_TuneCP5_13p6TeV_amcatnlo-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'], xsec=0.1851))
JOBS.append(dict(fname='WWW_4F_TuneCP5_13p6TeV_amcatnlo-madspin-pythia8.json', sample='WWW_4F_TuneCP5_13p6TeV_amcatnlo-madspin-pythia8',
                  das_names=['/WWW-4F_TuneCP5_13p6TeV_amcatnlo-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'], xsec=0.2328))
JOBS.append(dict(fname='WZZ_TuneCP5_13p6TeV_amcatnlo-pythia8.json', sample='WZZ_TuneCP5_13p6TeV_amcatnlo-pythia8',
                  das_names=['/WZZ-5F_TuneCP5_13p6TeV_amcatnlo-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'], xsec=0.06206))
JOBS.append(dict(fname='ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8.json', sample='ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8',
                  das_names=['/ZZZ-5F_TuneCP5_13p6TeV_amcatnlo-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'], xsec=0.01591))

# --- WG, VBF signal (direct 1:1 name match) ---
JOBS.append(dict(fname='WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json', sample='WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8',
                  das_names=['/WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'], xsec=671.5))
JOBS.append(dict(fname='VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8.json', sample='VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8',
                  das_names=['/VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM'], xsec=41.02))


def main():
    only = sys.argv[1:]
    for job in JOBS:
        if only and job['sample'] not in only:
            continue
        try:
            process_job(job)
        except Exception as e:
            print(f'  FATAL on {job["sample"]}: {e}', file=sys.stderr)
            import traceback; traceback.print_exc()


if __name__ == '__main__':
    main()
