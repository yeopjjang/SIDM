#!/usr/bin/env python3

import argparse
import subprocess

parser = argparse.ArgumentParser(description="Generate a Combine datacard from a template and run Combine.")

parser.add_argument("signal_name", help="Signal point name")
parser.add_argument("sig", type=float, help="Signal yield")
parser.add_argument("ttj", type=float, help="TTJets yield")
parser.add_argument("dyj", type=float, help="DYJets yield")
parser.add_argument("qcd", type=float, help="QCD yield")

args = parser.parse_args()

obs = args.ttj + args.dyj + args.qcd

with open("card_template.txt", "r") as f:
    template = f.read()


datacard = template.format(
    obs=f"{obs:.6f}",
    sig=f"{args.sig:.6f}",
    ttj=f"{args.ttj:.6f}",
    dyj=f"{args.dyj:.6f}",
    qcd=f"{args.qcd:.6f}",
)

card_name = f"datacards/{args.signal_name}.txt"

with open(card_name, "w") as f:
    f.write(datacard)

cmd = [
    "combine",
    "-M",
    "AsymptoticLimits",
    card_name,
    "-n",
    args.signal_name,
]

print("\nRunning:")
print(" ".join(cmd))
print()

subprocess.run(cmd, check=True)

print("\nDone!")
