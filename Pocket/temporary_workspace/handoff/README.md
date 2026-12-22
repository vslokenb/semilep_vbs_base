# Handoff bundle: VBS semileptonic PocketCoffea pipeline on Purdue AF

Refreshed 2026-12-22 (CST); first written 2026-11-18. These are **copies**. The live originals are in
`/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/`, and the Run-3 checklist is in
`run3_initial_config_jinw/pipeline_2023preBPix/`. Re-copy them if the originals have changed since.

The bundle covers two workflows: **Run 2 UL** (v31, complete) and **Run 3 2023** (preBPix in progress, postBPix
framework only). `AGENT_SETUP_HANDOFF.md` §5 says what Run 3 adds on top of the common setup.

## Read in this order

| # | File | What it is |
|---|---|---|
| 1 | `AGENT_SETUP_HANDOFF.md` | **Start here.** Covers the agent, its tools, current status, and step-by-step setup for a new user (accounts, apptainer, conda env, PocketCoffea checkouts, Dask workers, Claude skills, path rewrites, smoke test). §5 is Run 3. |
| 2 | `claude_config/platform_CLAUDE.md` | Purdue AF platform rules (copy of `/etc/claude-code/CLAUDE.md`, which every AF session already loads): quotas, storage visibility, Dask Gateway, proxies |
| 3 | `PIPELINE_RUNBOOK.md` | Run-2 operator runbook: grouping, cluster sizing, launch, failure modes, monitoring, rules of engagement |
| 4 | `CHECKLIST_2023preBPix.md` | Run-3 2023 operator checklist and living run log: blockers, fetches, config decisions, campaign log (sections A–L) |
| 5 | `GRID_WORKFLOW_NOTES.txt` | Lessons measured over the v29/v30 campaigns: `-ps`, the GIL, retries, XRootD limits, gateway hostname drift |
| 6 | `SHIPPING_MANIFEST.md` | Every param, SF, model and dataset file the Run-2 production configs depend on |
| 7 | `V28_COMBINE_HANDOFF.md` | Output `.coffea` structure and normalization for downstream/Combine |
| 8 | `MANIFEST_V29.md` | Example per-dataset output catalogue (v29, 2017 columnar) |
| 9 | `LIGHTWEIGHT_SETUP.md` | Building a new (any-physics) analysis from these files: skim, cuts, workflow, histogram and columnar configs, calibrations and weights, executors (`iterative`/`futures`/Dask/Condor), test ladder, run times, common errors |

## Claude skills (not in this bundle)
The working knowledge is also captured as 25 Claude Code skills in `/work/users/vsloken-fnal/claude-skills/`
(commit `ba38c05`, 2026-12-22). Start with `vbs-workspace-conventions`. The Run-3 skills are `run3-2023-campaign-ops`,
`run3-2023-config-family`, `run3-skims-and-datasets` and `run3-collaborator-inputs-fetch`. The repo has **no git
remote**, so copy it with the owner's consent and run its `install.sh`; see `AGENT_SETUP_HANDOFF.md` §3.10.

## Setup inputs

| File | Use |
|---|---|
| `environment.yml` | Conda env spec (now includes `xrootd=5.9.2`). |
| `patches/pocketcoffea_purdue_af.patch` | **Reference only.** These Purdue fixes are now committed on fork branch `nonprompt` (`6cd0912e`, in production commit `9dae4ca6`). |
| `patches/workspace_v31_uncommitted.patch` | **Reference only.** The v31 workspace state is committed and pushed (`semilep_vbs_base@ed545b3`); a plain clone reproduces it. |
| `claude_config/settings_permissions.json` | Claude Code permission allowlist (read-only shell and Dask MCP tools) to merge into the new user's `~/.claude/settings.json` |

## Quick start for the receiving agent
1. Read `AGENT_SETUP_HANDOFF.md` §3 and do the steps in order. Replace `<user>` and `<uid>` throughout.
2. Install the Claude skills (§3.10).
3. Run the environment check (§3.7), then the smoke test (§4).
4. Launch a campaign: Run 2 follows `PIPELINE_RUNBOOK.md` §4. Run 3 follows `AGENT_SETUP_HANDOFF.md` §5 and skill `run3-2023-campaign-ops`.
5. Run 3 needs the PocketCoffea branch `nonprompt-upstream-20261210` (on the fork since 2026-12-22, head `395ec3e4`) as a second checkout (§3.3).
