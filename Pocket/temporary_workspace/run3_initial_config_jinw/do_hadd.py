import os
import sys
import json
from multiprocessing import Pool
import subprocess
import ROOT as R

def do_hadd(group):
    try:
        outputfile, inputfiles = group
        # Create the output directory if it does not exist
        output_dir = os.path.dirname(group[0])
        os.makedirs(output_dir, exist_ok=True)
        print("Working on ", outputfile)
        chain = R.TChain('Events')
        for inputfile in inputfiles:
            chain.Add(inputfile)

        output_file = R.TFile.Open(outputfile, "RECREATE")
        output_tree = chain.CloneTree(-1)  # Clone all entries
        output_tree.Write()
        output_file.Close()
        del chain
        del output_tree
        del output_file
    except Exception as e:
        print(e)
        return outputfile

config = json.load(open("hadd.json"))
workload = []
p = Pool(6)

for dataset, conf in config.items():
    if len(sys.argv)> 1 and sys.argv[1] not in dataset:
        continue
    for outputfile, inputfiles in conf["files"].items():
        workload.append((outputfile, inputfiles))

     
failed = p.map(do_hadd, workload)

print("DONE!")
print("Failed files:")
for f in failed:
    if f:
        print(f)