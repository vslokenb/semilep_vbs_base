#!/usr/bin/env python3
"""
Update dataset JSON files with current file lists from DAS using site-specific redirectors.
For each DAS name, picks the best European T1 disk site and uses its redirector.
"""
import json, os, ast, subprocess, sys

DASGOCLIENT = '/cvmfs/cms.cern.ch/common/dasgoclient'
DATASETS_DIR = '/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3/datasets'

# Site priority for CERN lxplus users (closest European T1s first)
SITE_PRIORITY = [
    'T1_DE_KIT_Disk',
    'T1_FR_CCIN2P3_Disk',
    'T1_IT_CNAF_Disk',
    'T1_UK_RAL_Disk',
    'T1_ES_PIC_Disk',
    'T1_PL_NCBJ_Disk',
    'T1_RU_JINR_Disk',
    'T1_US_FNAL_Disk',
]

# site -> (redirector_prefix, path_prefix)
# full URL = redirector_prefix + path_prefix + logical_path (/store/...)
SITE_REDIRECTORS = {
    'T1_DE_KIT_Disk':     ('root://cmsdcache-kit-disk.gridka.de:1094/', ''),
    'T1_FR_CCIN2P3_Disk': ('root://ccxrdcms.in2p3.fr:1094/', ''),
    'T1_IT_CNAF_Disk':    ('root://xrootd-cms.infn.it/', ''),
    'T1_UK_RAL_Disk':     ('root://xrootd.gridpp.rl.ac.uk/', ''),
    'T1_ES_PIC_Disk':     ('root://xrootd-cms.pic.es/', ''),
    'T1_PL_NCBJ_Disk':    ('root://cms-xrd-global.cern.ch/', ''),  # fallback
    'T1_RU_JINR_Disk':    ('root://cms-xrd-global.cern.ch/', ''),  # fallback
    'T1_US_FNAL_Disk':    ('root://cmsdcadisk.fnal.gov/', '/dcache/uscmsdisk'),
}

ACTIVE_FILES = [
    'WtoLNu-2Jets_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_PTLNu-40to100_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_PTLNu-100to200_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_PTLNu-200to400_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_PTLNu-400to600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_PTLNu-600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_PTLNu-40to100_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_PTLNu-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_PTLNu-200to400_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_PTLNu-400to600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_PTLNu-600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'WtoLNu-2Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-10to50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_PTLL-40to100_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_PTLL-100to200_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_PTLL-200to400_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_PTLL-400to600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_PTLL-600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_PTLL-40to100_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_PTLL-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_PTLL-200to400_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_PTLL-400to600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'DYto2L-2Jets_MLL-50_PTLL-600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8.json',
    'TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8.json',
    'TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8.json',
    'TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8.json',
    'TBbarto2Q-s-channel_TuneCP5_13p6TeV_powheg-pythia8.json',
    'TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8.json',
    'TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8.json',
    'TbarWplus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8.json',
    'TWminus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8.json',
    'WW_TuneCP5_13p6TeV_pythia8.json',
    'WZ_TuneCP5_13p6TeV_pythia8.json',
    'ZZ_TuneCP5_13p6TeV_pythia8.json',
    'WWZ_4F_TuneCP5_13p6TeV_amcatnlo-pythia8.json',
    'WWW_4F_TuneCP5_13p6TeV_amcatnlo-madspin-pythia8.json',
    'WZZ_TuneCP5_13p6TeV_amcatnlo-pythia8.json',
    'ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8.json',
    'WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json',
    'ZGto2LG-1Jets_ntgc_5f_TuneCP5_13p6TeV_madgraphMLM-pythia8.json',
    'VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8.json',
    'SingleMuon.json',
    'EGamma.json',
]


def das_env():
    env = dict(os.environ)
    env['KRB5CCNAME'] = f"FILE:{os.environ.get('XDG_RUNTIME_DIR', '/tmp')}/krb5cc"
    return env


def query_disk_sites(das_name):
    r = subprocess.run(
        [DASGOCLIENT, '--query', f'site dataset={das_name}'],
        capture_output=True, text=True, env=das_env(), timeout=30
    )
    return [s.strip() for s in r.stdout.strip().split('\n') if '_Disk' in s]


def pick_best_site(sites):
    for preferred in SITE_PRIORITY:
        if preferred in sites:
            return preferred
    return None


def query_files(das_name):
    r = subprocess.run(
        [DASGOCLIENT, '--query', f'file dataset={das_name}', '--limit', '0'],
        capture_output=True, text=True, env=das_env(), timeout=120
    )
    if r.returncode != 0 or not r.stdout.strip():
        return []
    return [l.strip() for l in r.stdout.strip().split('\n') if l.strip()]


def query_summary(das_name):
    r = subprocess.run(
        [DASGOCLIENT, '--query', f'summary dataset={das_name}', '--limit', '0'],
        capture_output=True, text=True, env=das_env(), timeout=60
    )
    if r.returncode != 0:
        return None
    try:
        data = json.loads(r.stdout.strip())
        return data[0] if data else None
    except Exception:
        return None


def make_url(site, logical_path):
    if site is None:
        return 'root://cms-xrd-global.cern.ch/' + logical_path
    redirector, path_prefix = SITE_REDIRECTORS[site]
    return redirector + path_prefix + logical_path


def process_file(fname):
    path = os.path.join(DATASETS_DIR, fname)
    with open(path) as f:
        data = json.load(f)

    changed = False
    for key, entry in data.items():
        meta = entry.get('metadata', {})
        das_str = meta.get('das_names', '[]')
        try:
            das_names = ast.literal_eval(das_str)
        except Exception:
            das_names = []

        if not das_names or das_names == ['private']:
            print(f'  [{key}] SKIP (private)')
            continue

        all_files = []
        total_nevents = 0
        total_size = 0

        for das_name in das_names:
            disk_sites = query_disk_sites(das_name)
            site = pick_best_site(disk_sites)
            print(f'  [{key}] {das_name.split("/")[1][:40]} -> site={site} (available: {disk_sites})')

            files = query_files(das_name)
            if not files:
                print(f'    WARNING: no files from DAS for {das_name}')
                continue

            urls = sorted(make_url(site, f) for f in files)
            all_files.extend(urls)
            print(f'    {len(files)} files using {SITE_REDIRECTORS.get(site, ("global",""))[0] if site else "global"}')

            summary = query_summary(das_name)
            if summary:
                total_nevents += summary.get('nevents', 0)
                total_size += summary.get('file_size', 0)

        if all_files:
            old_count = len(entry.get('files', []))
            entry['files'] = all_files
            if total_nevents > 0:
                meta['nevents'] = str(total_nevents)
            if total_size > 0:
                meta['size'] = str(total_size)
            print(f'  [{key}] {old_count} -> {len(all_files)} files')
            changed = True
        else:
            print(f'  WARNING [{key}]: no files found, keeping original')

    if changed:
        with open(path, 'w') as f:
            json.dump(data, f, indent=4)
            f.write('\n')
        print(f'  Written: {fname}')
    else:
        print(f'  No changes: {fname}')


def main():
    for fname in ACTIVE_FILES:
        print(f'\nProcessing {fname}...')
        try:
            process_file(fname)
        except Exception as e:
            print(f'  FATAL: {e}', file=sys.stderr)
            import traceback; traceback.print_exc()


if __name__ == '__main__':
    main()
