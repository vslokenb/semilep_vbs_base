# Handoff: the "workbook manager" pipeline agent, and how to rebuild its working area for a new user

Written 2026-11-18 from the live state of user `vsloken-fnal`'s Purdue AF session. **Refreshed 2026-12-22 (CST)** for
the Run-3 2023 workflow, the Claude skills repo, and the fork and workspace now being fully pushed.
**Audience: a Claude Code agent** setting up an identical area for a different user.
Placeholders: `<user>` = the new user's Purdue username (`whoami`), `<uid>` = `id -u`.
Times in this file are US Central (CST).

There are two workflows. Set up §3 for either one; §5 adds what Run 3 needs on top.

| Workflow | Status | Operator doc | Claude skills |
|---|---|---|---|
| **Run 2 UL** (`config_validation` / `config_inverted`, v31) | complete | `PIPELINE_RUNBOOK.md` | `pocketcoffea-af-pipeline-ops`, `nonprompt-estimate-per-era` |
| **Run 3 2023** (preBPix / postBPix, `run3_initial_config_jinw/`) | in progress | `run3_initial_config_jinw/pipeline_2023preBPix/CHECKLIST_2023preBPix.md` | `run3-2023-campaign-ops`, `run3-2023-config-family`, `run3-skims-and-datasets`, `run3-collaborator-inputs-fetch` |

Read these first, in this order. They hold the measured details; this file only links them together:
1. `/etc/claude-code/CLAUDE.md`: Purdue AF platform rules (quotas, storage visibility, Dask Gateway, proxies). It is
   organization-managed and loaded in every AF session, so the new user already has it (copy in `handoff/claude_config/`).
2. The skill `vbs-workspace-conventions` (§3.10): envs, paths, era and category names, blinding, safety rules.
3. `PIPELINE_RUNBOOK.md`: the Run-2 operator runbook (grouping, cluster sizing, failure modes, rules of engagement).
4. `GRID_WORKFLOW_NOTES.txt`: lessons measured over the v29/v30 campaigns (the `-ps` verdict, the GIL, retries, XRootD limits, gateway hostname drift).
5. `SHIPPING_MANIFEST.md`: every param, SF and dataset file the two Run-2 production configs depend on.
6. `V28_COMBINE_HANDOFF.md`: output format for downstream consumers.
7. For Run 3: `run3_initial_config_jinw/pipeline_2023preBPix/CHECKLIST_2023preBPix.md` (§5).

All are in `/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace` (and in git).

---

## 1. What the agent is

| | |
|---|---|
| Job name | "Launch agent for pipeline runbook" (Claude Code background job `aa588e05`) |
| Started | 2026-09-03, cwd `/home/vsloken-fnal`, permission mode `auto`, effort `high` |
| Mandate | Run the process in `PIPELINE_RUNBOOK.md`: launch PocketCoffea campaigns on Dask Gateway, monitor them, diagnose failures, relaunch, keep the notes and runbook up to date |
| Campaign | **v31**: full Run 2 × (`config_validation.py`, `config_inverted.py`), with the `bdt_nov13` 10-fold BDTs and the `workflow_v9` jetcentral1..4 patch. Complete; the job finished 2026-12-11. The Run-3 2023 campaign is driven by a separate session (§5). |
| Hard rules | Known code bugs: stop and report, never fix (configs and workflow are user-owned). Never delete completed outputs. Kill the process tree before stopping the cluster. One Dask cluster per user. Use `query_storage_usage` before large writes. |

### Tools it uses (counted from the session transcript)

| Tool | Calls | Used for |
|---|---|---|
| `Bash` | ~1400 | launching runners with `nohup`, tailing logs, log mtime age, counting outputs, `pgrep`, `voms-proxy-info`, scheduler probes via `client.run_on_scheduler` |
| `mcp__purdue-af-agentic-interface__list_dask_clusters` | 55 | the single-cluster check before every launch; spotting PENDING clusters |
| `…__stop_dask_cluster` | 28 | killing stuck or stale clusters. **Use this before trying `Gateway().connect().shutdown()`, which hangs on a stuck cluster.** |
| `…__get_dask_worker_count` | 19 | confirming the cluster actually scaled |
| `…__query_dask_logs` | 16 | worker/scheduler errors. An empty result on a PENDING cluster means the scheduler pod never started (failure mode 6). |
| `…__get_facility_health` | 13 | separating facility-side problems from our own |
| `…__get_dask_cluster_usage` / `…__get_dask_cluster_info` | 5 / 2 | CPU/memory utilisation |
| `…__list_dask_cluster_options` | 4 | gateway limits (≤64 cores, ≤64 GiB per worker) |
| `…__query_storage_usage` / `…__scale_dask_cluster` | 1 / 1 | quota check; manual scaling |
| `Read` / `Edit` / `Write` | 36 / 32 / 13 | runbook and notes upkeep; new run scripts and option YAMLs |
| `Monitor`, `TaskStop`, `AskUserQuestion`, `Agent` | few | watchers and occasional user decisions |

Global allowlist (`~/.claude/settings.json`) pre-approves `ps`, `tail`, `find`, `ls` and the read-only Dask/health MCP tools. Copy it so a monitoring agent doesn't hit a permission prompt on every status check.

### Workspace scripts it drives

| Script | Role |
|---|---|
| `run_v31_all.sh` | Top-level chain: loops `2016_PreVFP → 2016_PostVFP → 2017 → 2018`, calls `run_v30_year.sh` with `PREFIX=v31`, logs to `logs/run_v31_<YEAR>_<ts>.log`, writes the current log path to `.current_log_v30` |
| `run_v30_year.sh` | One era: validation pass, then inverted pass. Each pass runs up to 3 attempts. Non-ttbar datasets run as one invocation; the two ttbar datasets run as a separate invocation capped at `TT_CAP` files. Stops clusters between invocations. Runs inside the apptainer image. |
| `run_inside_v30.sh` | The `pocket-coffea run … -e dask@purdue-af --process-separately` call, inside the container; activates `my-env` and sets `PYTHONPATH`, `PYTHONUNBUFFERED` and `OMP_*=1` |
| `v30_missing.py` | Lists dataset keys that have no `output_<key>.coffea` yet. Drives per-dataset resume (data samples expand into per-era keys). |
| `watch_v30_year.sh` | Read-only watcher (never kills or deletes). Alerts when a dataset is written or fails, and when the chain exits. Expires after 24 h by default and must be re-armed. Its first "ALERT" on startup is cosmetic. |
| `custom_v30_2018.yaml` | Run options in use: 50 workers × 1 core × 6 GiB, chunksize 20000, tree-reduction 4, retries 3 |

## 2. Status at 2026-12-22 11:26 CST

**Run 2 (v31): complete.** Every era has all its dataset outputs, and each validation directory holds exactly one merged
nonprompt file `nonp_*.coffea`:

| Era | `v31_validation_<era>` | `v31_inverted_<era>` |
|---|---|---|
| 2016_PreVFP | 55 + nonp | 56 |
| 2016_PostVFP | 51 + nonp | 52 |
| 2017 | 55 + nonp | 56 |
| 2018 | 53 + nonp | 54 |

During the campaign, a single `scheduler-connection-lost` killed the Dask client (17 Nov). Under `-ps` that made every
remaining dataset fail instantly with `ClosedClientError`, and the attempt-2 retry recovered them. The chain still does
not abort on `ClosedClientError`.

**Run 3 (2023 preBPix): running** in a separate session (job `efec2b58`, "semilep 2023prebpix pipeline setup"). It was
last reported as "20/20 control regions done; W 1J stitch at 76%"; the current driver is `pipeline_2023preBPix/chain_j50eta13.sh`.
postBPix has its framework and local smoke tests only. The live status and run log are sections E–L of the checklist.

**Code state:** everything production reads is committed and pushed. The exceptions are the Run-3 PocketCoffea branch
and the skills repo (§3.3, §3.10).

---

## 3. Prerequisites to rebuild the exact area for a new user

### 3.0 Accounts and credentials (the user must do these; an agent cannot)
- Purdue AF account, plus a CMS VO membership with a grid certificate installed in `~/.globus/`.
- Read access to `root://cmseos.fnal.gov//eos/uscms/store/group/lnujj/semilep_vbs_skim/`. All 2407 dataset file entries point there. **XCache does not serve these group skims.**
- GitHub access to `vslokenb/semilep_vbs_base` (private, SSH) and `vslokenb/PocketCoffea` (branches `nonprompt` and, for Run 3, `nonprompt-upstream-20261210`).
- For Run 3 only: inputs that only Jin has (BDT directories, tagger SFs, era correction JSONs) come from his lxplus/AFS area, so the user needs lxplus access (§5).
- An AF session sized for a client process (a few cores is fine; the work runs on gateway workers). The Purdue AF MCP server is preconfigured in AF sessions.

### 3.1 Directory layout (everything under `/work`, never `/home`)
```
/work/users/<user>/
├── envs/my-env/                                  # conda env (Python 3.11)
├── latest_poco/PocketCoffea/                     # fork, branch nonprompt: Run 2 (on PYTHONPATH)
├── latest_poco/PocketCoffea_upstream_20261210/   # fork + upstream main, branch nonprompt-upstream-20261210: Run 3 (POCO=)
├── claude-skills/                                # Claude skills repo, symlinked into ~/.claude/skills (§3.10)
├── semilep_vbs_base/Pocket/temporary_workspace/  # analysis workspace = cwd for all runs
└── x509up_u<uid>                                 # worker-visible proxy copy
```

### 3.2 Runtime environment: host → apptainer → conda env → Dask workers
Every run goes through four layers. Each one supplies something the others don't. All of the following was verified on 2026-11-18.

**Layer 1: the AF session (host).** AlmaLinux 8 JupyterHub pod.
- `apptainer` 1.5.4 is at `/usr/bin/apptainer` (`singularity` is an alias).
- There is **no conda hook on the host**: `/usr/local/etc/profile.d/conda.sh` exists only inside the container. Run the conda steps below inside the container.
- Session env vars the run depends on, all preset by the AF (don't set them yourself):
  - `JUPYTERHUB_API_TOKEN`: Dask Gateway auth (`DASK_GATEWAY__AUTH__TYPE=jupyterhub`)
  - `DASK_GATEWAY__ADDRESS`, `DASK_GATEWAY__PROXY_ADDRESS`
  - `NB_UID`, `NB_GID`, `NB_USER`: the executor forwards these to workers
  - `X509_CERT_DIR=/cvmfs/cms.cern.ch/grid/etc/grid-security/certificates`
- Apptainer passes the host environment through by default, and the token is visible inside the container. **Never add `--cleanenv` or `-e`**; that strips the token and the gateway refuses the cluster.
- `rsync` does not exist anywhere (host, container or env). Use `cp -a` or `scp`.

**Layer 2: the container.**
- Image: `/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest`
  - A cvmfs symlink to an unpacked AlmaLinux 9.6 image. `latest` floats; it currently resolves to `.flat/29/29390d73…`.
  - To freeze the setup, record `readlink -f <image>` at setup time.
- What the container provides:
  - the EL9 userland
  - conda 25.7.0 with its hook at `/usr/local/etc/profile.d/conda.sh`
  - `voms-proxy-*`
  - `/etc/grid-security/certificates`
  - its own Python 3.11.13 at `/usr/local/bin/python`. **This interpreter is not used**: the conda env replaces it.
- Bind mounts (exactly as in `run_v30_year.sh`):
  ```
  -B /work/users/<user>/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/
  ```
  - `/work/users/<user>` carries the env, code, workspace and proxy.
  - The cvmfs binds carry the JERC/jsonpog corrections and the CA certificates.
  - `/tmp` and `/etc/sysconfig` are kept as the original setup has them.
- Invocation pattern: `apptainer exec "${BINDS[@]}" "$IMG" bash <workspace>/run_inside_v30.sh <args>`

**Layer 3: the conda env `my-env`** (`/work/users/<user>/envs/my-env`, about 3.2 GB). Create it **inside the container**:
```bash
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
apptainer exec -B /work/users/<user>/ -B /cvmfs -B /tmp "$IMG" bash -lc '
  source /usr/local/etc/profile.d/conda.sh
  conda env create -p /work/users/<user>/envs/my-env -f <workspace>/environment.yml
  conda activate /work/users/<user>/envs/my-env
  pip install -e /work/users/<user>/latest_poco/PocketCoffea
'
```
- `environment.yml` now includes `xrootd=5.9.2` (added 2026-11-20). It provides the `XRootD` Python bindings and `xrdfs`/`xrdcp`, without which uproot cannot open the `root://cmseos.fnal.gov` inputs. If an older copy of the spec lacks it, `conda install -c conda-forge xrootd=5.9.2`.
- Versions in the running env:

  | package | version |
  |---|---|
  | python | 3.11 |
  | coffea | 0.7.29 |
  | awkward | 1.10.5 |
  | uproot | 4.3.7 |
  | dask / distributed | 2026.3.0 |
  | dask-gateway | 2025.4.0 |
  | **numpy** | **1.26.4** (must stay < 2) |
  | pandas | 3.0.2 |
  | numba | 0.65.0 |
  | hist | 2.10.1 |
  | correctionlib | 2.7.0 |
  | xgboost | 3.2.0 |
  | onnxruntime | 1.24.4 |
  | scikit-learn | 1.8.0 |
  | omegaconf | 2.3.0 |
  | vector | 1.4.3 |
  | cloudpickle | 3.1.2 |
  | xrootd | 5.9.2 |
  | pocket-coffea | 0.9.9 |
- Merge `.coffea` outputs with this interpreter. The global pixi env's numpy 2 writes pickles the downstream scripts cannot read.
- This is a conda env by deliberate choice, so the platform's "use pixi" guidance does not apply here. It must sit on `/work`, because the Dask workers activate it.
- **Which PocketCoffea runs** is decided by `PYTHONPATH`, not by the pip install. In the original env the editable install points at an *older* checkout (`/work/users/vsloken-fnal/PocketCoffea`), and `PYTHONPATH=/work/users/<user>/latest_poco/PocketCoffea` shadows it.
  - For a new user, install from `latest_poco` (as above) so the two agree, and keep exporting `PYTHONPATH` anyway.
  - Check: inside the container, `python -c "import pocket_coffea; print(pocket_coffea.__file__)"` must print the `latest_poco` path.

**What `run_inside_v30.sh` sets inside the container (all required):**
```bash
source /usr/local/etc/profile.d/conda.sh
conda activate /work/users/<user>/envs/my-env
export PYTHONPATH=/work/users/<user>/latest_poco/PocketCoffea   # patched fork
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH       # env libs (xrootd, xgboost) before the image's
export PYTHONUNBUFFERED=1                                        # otherwise a stalled launch logs nothing
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```
`run_v30_year.sh` exports `X509_USER_PROXY=/work/users/<user>/x509up_u<uid>` on the host. Apptainer passes it into the container.

**Layer 4: the Dask Gateway workers.**
- Workers do **not** run in the apptainer image, and they don't inherit the session environment.
- `executors_purdue_af.py` creates the cluster with `conda_env=<my-env path>` and forwards only an allowlist of variables:
  - `NB_UID`, `NB_GID`, `PYTHONPATH`, `LD_LIBRARY_PATH`, `X509_CERT_DIR`, `PATH`, `X509_USER_PROXY`
  - plus the `OMP_*` thread variables, added by the Purdue commit on the fork (§3.3)
- So everything a worker needs must be on `/work` (or `/depot`/`/cvmfs`): the env, the `latest_poco` code, the workspace (`workflow_v9` is shipped by value with cloudpickle, but params, SF and BDT files are read from disk) and the proxy.
- `custom-setup-commands` in the YAMLs is **ignored** by `dask@purdue-af`.
- Gateway limits: at most 64 cores and 64 GiB per worker, one cluster per user.

### 3.3 PocketCoffea fork (Run 2; all patches now pushed)
```bash
cd /work/users/<user>/latest_poco
git clone -b nonprompt git@github.com:vslokenb/PocketCoffea.git
cd PocketCoffea && git checkout 9dae4ca6      # production commit (2026-12-14)
pip install -e .                              # into my-env
```
`9dae4ca6` already contains the two Purdue fixes, committed as `6cd0912e` "Purdue AF: cap per-task threads on workers
and use the adapted chunksize". Nothing needs to be applied by hand, and `handoff/patches/pocketcoffea_purdue_af.patch`
is now for reference only. The two fixes:
1. `executors_purdue_af.py` forwards `OMP_NUM_THREADS` and the other thread variables to workers. Without them, BLAS
   takes about 22 threads per task. This one only matters for `dask@purdue-af`.
2. `runner.py` (`-ps` path) uses the adapted chunk size, with a floor of 5000 events. It works on any executor; it is a
   speedup only and does not change results.

The branch also has the cut-based electron ID commits (`e117ec73`, `fd1114fa`) and the JERC SF-layout fix (`a4704f09`).
Check which code actually runs: `python -c "import pocket_coffea.scripts.runner as m; print(m.__file__)"` should print
the `latest_poco` path.

**Run 3 uses a different checkout.** It is the branch `nonprompt-upstream-20261210` (the fork merged with upstream main
on 2026-12-10, for the newest lepton/EGM/MUO/JME tags), checked out as a git worktree at
`latest_poco/PocketCoffea_upstream_20261210`. **As of this refresh, that branch exists only in
`vsloken-fnal`'s local repository and is not on GitHub.** Ask the owner to push it first:
```bash
git -C /work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210 push -u origin nonprompt-upstream-20261210
```
Then:
```bash
git -C /work/users/<user>/latest_poco/PocketCoffea worktree add ../PocketCoffea_upstream_20261210 nonprompt-upstream-20261210
```
Run 3 selects it with `POCO=` (§5); don't `pip install` it over the Run-2 checkout.

### 3.4 Analysis workspace (a plain git clone now works)
```bash
cd /work/users/<user> && git clone git@github.com:vslokenb/semilep_vbs_base.git
```
- **Run 2:** commit `ed545b3` (2026-11-20) added everything the Run-2 production configs read: the `bdt_nov13/` models,
  all `${config_dir:}`-referenced SF/correction files, the dataset JSONs, the v31 configs and workflows, the run
  scripts and run-option YAMLs, and the docs. It was verified from a fresh clone: all 160 classifier paths resolved,
  and the same 214 datasets loaded as in the live area.
- **Run 3:** commit `81624d6` (2026-12-16) backed up the 2023 setup: `run3_initial_config_jinw/` (configs, workflows,
  `pipeline_2023preBPix/` scripts and checklist, params, datasets, BDT directories) plus the derived correctionlib inputs
  (DeepMET xy and recoil, boosted-control fat-jet SFs, the 2023 preBPix fake-lepton weights).
- **Not in git:** `.coffea` outputs, plots and logs. Don't copy outputs from another user's area without the owner's
  consent; `/work` has a 100 GB quota.

The param YAMLs use `${config_dir:}`, so the tree can be moved anywhere without editing paths.

**Known open issue (Run 2):** the first line of `params/pileup.yaml` reads `pileupJSONfiles::` (two colons), so
PocketCoffea never reads that block. 2017 therefore runs with the default pileup weights, and the referenced
`puWeights_17.json` (which does not exist) is never opened. Fixing it means removing the extra colon and choosing the
2017 file (`params/puWeights_2017.json` or `puWeights.json.gz`). That changes the physics, so it is the user's decision.

### 3.5 Hardcoded paths to rewrite for `<user>`
These scripts embed `/work/users/vsloken-fnal` and `x509up_u2070155`:
`run_v31_all.sh`, `run_v30_year.sh` (`WORKDIR`, `BINDS`, `PY`, `X509_USER_PROXY`), `run_inside_v30.sh` (conda env, `PYTHONPATH`, `cd`), `watch_v30_year.sh`, and the `custom-setup-commands` block in each `custom_*.yaml` (inert for `dask@purdue-af`, but keep it consistent). Find them all with:
```bash
grep -rl "vsloken-fnal\|2070155" --include='*.sh' --include='*.yaml' --include='*.py' .
```

### 3.6 Run options: required gateway override
PocketCoffea's defaults still name `dask-gateway-k8s…`, which no longer resolves, and the executor ignores the `DASK_GATEWAY__*` env vars. Every run-options YAML must contain:
```yaml
gateway-address: "http://dask-gateway.geddes.rcac.purdue.edu"
gateway-proxy-address: "traefik-dask-gateway.cms.geddes.rcac.purdue.edu:8786"
```
`custom_v30_2018.yaml` (used by v31) already has them; older option YAMLs may not. Check any YAML you copy before using it, and confirm the name resolves with `getent hosts dask-gateway.geddes.rcac.purdue.edu`. The failure signature is a `ClientConnectorDNSError` about 2 minutes after launch.

### 3.7 Environment check (run once after setup, before any launch)
```bash
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
apptainer exec -B /work/users/<user>/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/ "$IMG" bash -c '
  source /usr/local/etc/profile.d/conda.sh
  conda activate /work/users/<user>/envs/my-env
  export PYTHONPATH=/work/users/<user>/latest_poco/PocketCoffea LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
  which python pocket-coffea xrdfs voms-proxy-info
  python -c "import XRootD, numpy, coffea, dask_gateway, xgboost, pocket_coffea; print(numpy.__version__, pocket_coffea.__file__)"
  [ -n "$JUPYTERHUB_API_TOKEN" ] && echo "gateway token visible"
  ls $X509_CERT_DIR >/dev/null && echo "CA certs OK"
  voms-proxy-info -file $X509_USER_PROXY -timeleft
  xrdfs cmseos.fnal.gov ls /eos/uscms/store/group/lnujj/semilep_vbs_skim | head -3
'
```
Expected results:
- `python`, `pocket-coffea` and `xrdfs` resolve to `my-env`.
- numpy is 1.26.x.
- `pocket_coffea` resolves to `latest_poco`.
- The token is visible and the CA certs are found.
- The proxy shows more time left than the run will take.
- The skim directory lists.

### 3.8 Proxy (every campaign)
```bash
export X509_USER_PROXY=/work/users/<user>/x509up_u$(id -u)
voms-proxy-init -voms cms -valid 192:00
voms-proxy-info -file $X509_USER_PROXY -timeleft     # must exceed run duration
```
The executor refuses a proxy outside `/work` or `/depot`. A stale proxy fails with `Auth failed: No protocols left to try`.

### 3.9 Agent configuration for the new user
- Copy `~/.claude/settings.json`'s `permissions.allow` list (§1).
- Launch the agent as a background job with `--permission-mode auto --effort high`, cwd set to the workspace. Point it at `PIPELINE_RUNBOOK.md` and this file.
- Have it validate corrections before the first launch (runbook §7). A name mismatch fails on the first chunk of every group and looks like a total outage.
- Install the Claude skills (§3.10). They carry most of the operational knowledge, and an agent with them loaded needs
  far less of this document.
- Times in status reports should be US Central (`TZ=America/Chicago`). Since 2026-12-14 the workspace scripts print
  CST/CDT; logs written before that date are UTC.

### 3.10 Claude skills repo
`/work/users/vsloken-fnal/claude-skills/` holds 25 skills distilled from the working sessions. The latest commit is
`ba38c05` (2026-12-22), which added the four `run3-*` skills and Run-3 notes in five others. Start with
`vbs-workspace-conventions`; its last table indexes every other skill by task.
```bash
/work/users/<user>/claude-skills/install.sh          # symlinks every skill into ~/.claude/skills
```
- **The repo has no git remote.** To give a new user the skills, copy it with the owner's consent
  (`cp -a /work/users/vsloken-fnal/claude-skills /work/users/<user>/`), or ask the owner to push it to GitHub and clone it.
- The skills hard-code `vsloken-fnal` paths and its proxy UID. Rewrite them the same way as §3.5:
  `grep -rl "vsloken-fnal\|2070155" /work/users/<user>/claude-skills/skills`.
- Some skills hold dated "Reference values". Treat those as snapshots, not current facts.

## 4. Smoke test before a full campaign
1. `query_storage_usage`: confirm `/work` headroom. A full v31 campaign is about 23 GB of histograms; columnar configs are far larger (2.2 KB/event).
2. `list_dask_clusters`: confirm no cluster exists.
3. In `my-env` inside the container: `python -c "import config_validation"` from the workspace. This checks imports and `${config_dir:}` resolution.
4. One small dataset, one year:
   `bash run_inside_v30.sh config_validation.py smoke_test <one_dataset_key> custom_v30_2018.yaml 5 "" 2018`.
   Then confirm `smoke_test/output_<key>.coffea` exists. Don't use `-t/--test` timings to estimate throughput; they understate it about 5×.
5. Launch the chain with `nohup`, start the watcher, and include **log mtime age** in every status check. Launch hangs and hung workers look healthy on every other signal.

---

## 5. Run 3 (2023 preBPix / postBPix): what to add on top of §3

The Run-3 workflow reuses the §3 stack: the apptainer image, `my-env`, the proxy on `/work` and the gateway override.
It differs in four ways:

| | Run 2 | Run 3 2023 |
|---|---|---|
| Configs | `config_validation.py`, `config_inverted.py` | `run3_initial_config_jinw/config_semilep_evaluateMC_2023_<era>_v2_blinded_{nominal,fullvar}[_stitch].py`, `config_invertlepton_2023_*`, `config_nonprompt_2023_*`, `config_QCD_VR_*`, `config_METcorr*_2023_*` (naming and lineage: skill `run3-2023-config-family`) |
| PocketCoffea | `latest_poco/PocketCoffea` (`nonprompt`) on `PYTHONPATH` | `POCO=latest_poco/PocketCoffea_upstream_20261210` for main/stitch/inverted/VR/fullvar and post-processing. The FR measurement, `preflight.py` and the build tests still use the Run-2 checkout. |
| Driver | `run_v31_all.sh` → `run_v30_year.sh`, per-dataset `-ps` | `pipeline_2023preBPix/run_planned.sh`: planner-grouped (`pipeline_2023preBPix/planner/plan_scaling.py`), `group-samples` packing, pass 0 at 150 workers, then retry passes at 75; chained by `chain_*.sh` |
| Inputs | all in git | Collaborator files come from Jin's lxplus/AFS area via `fetch_jinw_v2.sh`, `fetch_jinw_postbpix_inputs.sh` and `fetch_from_lxplus.sh` (skill `run3-collaborator-inputs-fetch`). Skims and datasets: `datasets/skimmed_2023.json` (skill `run3-skims-and-datasets`). |

Setup steps, in order:
1. Do §3 completely, including the Run-3 worktree in §3.3 and the skills in §3.10.
2. In `run3_initial_config_jinw/pipeline_2023preBPix/`, rewrite the hard-coded `vsloken-fnal` paths and proxy UID (§3.5 grep).
3. Run the preflight check:
   `my-env python pipeline_2023preBPix/preflight.py --stage main` (and `--stage metxy` / `--stage metrecoil` if those
   stages are rerun). It writes `preflight_status_<stage>.md` and lists blockers: proxy, fork functions, params files,
   DeepMET JSONs, BDT directories.
4. Resolve the blockers. Missing collaborator files have to be fetched from lxplus. **Not on disk anywhere:**
   `bdt_22EElumi_v5_cuttau21p45_WV_WvsQCD/` (35 models referenced by Jin's params) and some `/afs/.../jinw/...` model
   folders. Only Jin can supply them. Don't substitute the Run-2 `output_boosted_control_*` SFs for the 2022/2023 ones.
5. Run the build test and the 1-chunk smoke test, then launch with `run_planned.sh` as skill `run3-2023-campaign-ops`
   describes. One Dask cluster per user, so never launch while another campaign is running.
6. Keep `CHECKLIST_2023preBPix.md` up to date (sections A–L and the run log). The user asked for it to be maintained
   as the living record.

Rules specific to Run 3:
- The signal regions are blinded (`*_blinded_*` configs).
- Use the planner driver, not a per-dataset loop: `nevents` in `skimmed_2023.json` is post-skim, and the per-dataset driver was measured at about 80 h for main at 75 workers. A heavy group takes 2.5–3 h at about 75 workers.
- Never edit Jin's files (configs, workflows, params). Copy, rename, and put a dated comment at the top saying what changed. Newest-tag overrides go in `params/params_2023_latest_overrides.yaml`, which loads last.
- `--limit-files` is for preliminary iterations only, not for the production pass.
