# Dask cluster planner for PocketCoffea: method and Purdue AF adaptation

As of 2026-12-10. Files in this bundle:

- `README.md` — this note
- `plan_scaling.py` — the planner (Python 3, standard library only)
- `example_cmslpc_2018_3h/` — the plan it produced for cmslpc 2018 (`c01.yaml`, `c02.yaml`, `c03.yaml`, `commands.sh`), as an example of the output

## Purpose

The planner sizes Dask clusters for a PocketCoffea run so that workers stay busy and one year finishes in a chosen wall time. It was built for cmslpc (`dask@lpc`) and this note says what must change to use it on Purdue AF (`dask@purdue-af`).

It exists because PocketCoffea gives no per-dataset control:

- One `pocket-coffea run` creates one cluster with one worker count and one memory size, reused for every dataset.
- With `--process-separately`, each dataset is its own Dask job. A dataset with fewer chunks than workers leaves the rest idle, and still takes one full chunk-time.
- On cmslpc this gave 18% utilization: 400 workers for 16.4 h, of which about 1,200 worker-hours were used. 40 of 45 datasets used 2 to 80 workers each.

The planner does not change PocketCoffea. It only chooses how many invocations to run, with how many workers each, and which samples to merge into one Dask job through the `group-samples` run option.

## Method

The planner reads the dataset JSON files, sums events and files per sample for one year, and then works in four steps.

1. **Cost per sample.** Worker-hours = events / 1000 × rate / 3600, with one rate for MC and one for data (seconds per 1000 events on one core). Chunks = ceil(events / chunksize + files / 2), because a chunk never spans two files.
2. **Clusters.** Capacity of one cluster = max workers × target hours × efficiency (default 0.85). A sample costing at least half of that gets a cluster of its own. The rest are packed by first-fit decreasing.
3. **Workers per cluster.** Workers = ceil(worker-hours / (target hours × efficiency)), limited to the range from min workers to max workers and never more than the number of chunks.
4. **Groups inside a cluster.** Samples are merged, largest first, until a group holds at least `min-rounds` (default 3) chunk-times of work per worker. MC and data are grouped separately because their chunk times differ by about 40 times. A leftover that cannot reach the threshold joins the previous group.

Predicted wall time of a group = worker-hours / min(workers, chunks) + one chunk-time for the unfilled tail. A cluster's wall time is the sum over its groups, since groups run one after another on the same cluster.

Each group becomes one output file, named `<group>_<year>`. A failed group loses only that group's work. A single-sample cluster is one group, so a failure there loses the whole sample.

## Measured inputs

The two rates are the only physics-dependent inputs, and they were measured on cmslpc only. They apply to `config_validation_systematics.py` with 55 shape variations, chunksize 20,000, one core and 8 GB per worker.

| Quantity | cmslpc value |
| --- | --- |
| MC rate | 46 s per 1000 events (34 to 58 across samples) |
| Data rate | 1.1 s per 1000 events |
| One 20,000-event MC chunk | 12 to 20 min |
| Time per variation pass | 16 s (nominal pass 28 s) |
| Share of chunk time spent on file reading | 1 to 2% |
| 2018 total | about 357M events, 18,200 chunks, 3,600 worker-hours |
| TTToSemiLeptonic / TTTo2L2Nu share | 1,573 / 843 worker-hours |

A backtest on the non-ttbar MC of that run gave 1,020 predicted against 960 measured worker-hours, so the model is about 7% conservative there.

To re-measure a rate elsewhere, run one mid-sized MC sample and one data sample with the same config and chunksize, then divide the summed per-chunk processing seconds by events / 1000. Use per-chunk processing time from the worker logs, not Dask task durations: task durations include time queued on the worker.

## Adapting to Purdue AF

On Purdue the grouping step carries over unchanged, but clusters must run one after another and the worker count is capped far lower. The Purdue facts below come from earlier runs with lighter configs; none were measured with the 55-variation config.

| Planner input | cmslpc | Purdue AF | Reason |
| --- | --- | --- | --- |
| Clusters at once | all | 1 | Dask Gateway allows one cluster per user |
| `--max-workers` | 600 | about 50 | throughput stopped rising near 50 concurrent xrootd file opens |
| `--memory` | 8GB (12GB for ttbar) | 4 to 6 GiB | 2 GiB per worker gave `KilledWorker`; 4 to 6 GiB was stable |
| Cores per worker | 1 | 1 | throughput followed worker count, not cores |
| `--chunksize` | 20000 | 20000 | stable at both sites |
| Rates | measured | not measured | re-measure before trusting any wall time |

Consequences for the plan:

- **Run the planner's clusters in sequence.** The predicted total is the sum of the cluster wall times, not the longest one.
- **Set the target from the cap, not the other way round.** With 50 workers and the cmslpc rates, 2018 with all variations is about 3,600 / (50 × 0.85) ≈ 85 hours. A few-hour target is not reachable on Purdue at this worker count; the planner will flag clusters as over target.
- **Grouping still pays.** It removes the one-chunk-time floor per small dataset and keeps all 50 workers busy across the many small samples.
- **Gateway addresses need overriding** in the run options: `http://dask-gateway.geddes.rcac.purdue.edu` and `traefik-dask-gateway.cms.geddes.rcac.purdue.edu:8786`. The `queue` and `custom-setup-commands` options have no effect on Purdue.
- **Existing Purdue settings to keep:** `tree-reduction: 4`, `retries` 1 to 3, and the ttbar samples in a separate pass, as in `run_inside_v30.sh` and `custom_v30_2018.yaml` (50 workers × 1 core × 6 GiB).

## Running it

The planner needs only Python 3 and the dataset JSON files; it submits nothing. Put `plan_scaling.py` in a subdirectory of the analysis workspace (for example `lpc/`), next to a `datasets/` directory, or pass `--datasets-dir`.

The cmslpc plan in `example_cmslpc_2018_3h/` was made with:

```bash
python3 lpc/plan_scaling.py --year 2018 --target-hours 3 \
  --tag-prefix dask_syst_2018_plan3h \
  --memory-for 'TTTo*=12GB' \
  --exclude 'WJetsToLNu_TuneCP5_13TeV-*' \
  --outdir lpc/plans/2018_3h
```

A Purdue starting point, to be corrected once the rates are measured there:

```bash
python3 lpc/plan_scaling.py --year 2018 --target-hours 24 \
  --max-workers 50 --memory 6GB \
  --mc-sec-per-kevt <measured> --data-sec-per-kevt <measured> \
  --tag-prefix purdue_2018 \
  --exclude 'WJetsToLNu_TuneCP5_13TeV-*' \
  --outdir plans/purdue_2018
```

Outputs:

- `cNN.yaml`, one per cluster: a `group-samples:` block mapping group names such as `c03_g01` to sample lists. This part is site-independent. Append it to the Purdue run-options YAML for that pass.
- `commands.sh`: one launch line per cluster. These lines call the cmslpc wrapper `run_lpc.sh` and cannot be used on Purdue. Take from each line only the sample list, the worker count and the memory.

On Purdue, each cluster becomes one `pocket-coffea run ... -e dask@purdue-af --process-separately` call with its own run-options YAML holding `scaleout`, `mem-per-worker`, `chunksize` and the `group-samples` block, restricted to that cluster's samples.

The `--exclude` pattern drops the two inclusive WJets samples, which are in the dataset files but commented out of the config. Any sample the config does not process must be excluded, or the worker-hours are overestimated.

## Limits and unverified points

The plan had been smoke-tested only offline when this note was written; the first full cmslpc run with it started on 10 December 2026 and had not finished.

- **`group-samples` support.** Confirmed in the PocketCoffea copy on cmslpc (branch `nonprompt`): groups are matched on the `sample` metadata field and looped per year. Check that the PocketCoffea version on Purdue has the option before relying on it.
- **How to restrict a run to a sample list on Purdue.** The cmslpc wrapper has `--filter-samples` and `--filter-years`. The equivalent for a plain `pocket-coffea run` was not checked; see `pocket-coffea run --help` or the existing Purdue drivers.
- **The 50-worker cap.** It was observed with remote xrootd reads. If the inputs are on storage local to Purdue it may not apply, and `--max-workers` can be raised.
- **Memory.** No per-chunk peak memory was measured at either site. The 12 GB for ttbar on cmslpc is a guess made after one TTTo2L2Nu chunk killed 11 workers; the cause was not found.
- **Fixed worker counts.** The cmslpc copy of PocketCoffea uses a fixed `scale(N)`. The stock Purdue executor uses `adapt(min=N, max=N)`, which should behave the same.
- **`adapt_chunksize`** is computed by the runner but never applied, so chunksize is the same for every dataset in a run.
- **Dead clusters.** Nothing in the plan detects a cluster whose workers have all died; on cmslpc one run sat at 0% for 41 hours. Check progress by hand.
- **Cost model.** One MC rate is used for all samples, though the measured spread is 34 to 58 s per 1000 events. Fixed per-chunk overhead is not modelled.
- **Command emitter.** Only the `./lpc/run_lpc.sh` line near the end of `plan_scaling.py` is specific to cmslpc.
