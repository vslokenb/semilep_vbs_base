#!/bin/python3
import os
import sys
import json
from multiprocessing import Pool
import subprocess
import ROOT as R

def do_hadd(group):
    try:
        outputfile, inputfiles = group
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

json_file = sys.argv[3] if len(sys.argv) > 3 else "hadd.json"
config = json.load(open(json_file))
files = config[sys.argv[1]]["files"][sys.argv[2]]

failed = []
out = do_hadd((sys.argv[2], files))
if out:
    failed.append(out)

print("DONE!")
print("Failed files: ", failed)
if len(failed):
    sys.exit(1)
