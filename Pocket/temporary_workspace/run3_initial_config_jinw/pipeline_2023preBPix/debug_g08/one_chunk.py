# Run the processor on ONE chunk locally (no Dask) and report peak memory / exceptions. Usage: one_chunk.py <file_index> <start> <stop>
import sys, os, json, time, resource, traceback
sys.path.insert(0, os.getcwd())
from pocket_coffea.utils.utils import load_config
from coffea.nanoevents import NanoEventsFactory, NanoAODSchema
idx, start, stop = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cfg = load_config("config_semilep_evaluateMC_2023_preBPix_blinded.py", save_config=False)
key = [k for k in cfg.filesets if k.startswith("WtoLNu-2Jets_PTLNu-200to400_1J") and k.endswith("2023_preBPix")][0]
ds = cfg.filesets[key]
fn = [f for f in ds["files"] if f.endswith(f"_{idx}.root")][0]
meta = dict(ds["metadata"]); meta.update(dataset=key, filename=fn, treename="Events", entrystart=start, entrystop=stop, fileuuid="debug")
print("file", fn, start, stop, flush=True)
t0 = time.time()
ev = NanoEventsFactory.from_root(fn, entry_start=start, entry_stop=stop, schemaclass=NanoAODSchema, metadata=meta).events()
print("loaded", len(ev), "events in %.0fs; maxrss %.2f GiB" % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
try:
    out = cfg.processor_instance.process(ev)
    print("OK in %.0fs" % (time.time()-t0))
except Exception:
    traceback.print_exc()
print("peak RSS %.2f GiB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
