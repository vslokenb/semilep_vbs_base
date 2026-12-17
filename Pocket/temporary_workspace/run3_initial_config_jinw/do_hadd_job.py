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
files = config[sys.argv[1]]["files"]

failed = []
for outputfile, inputfiles in files.items():
    out = do_hadd((outputfile, inputfiles))
    if out:
        failed.append(out)
        
print("DONE!")
print("Failed files: ", failed)
if len(failed):
    sys.exit(1)