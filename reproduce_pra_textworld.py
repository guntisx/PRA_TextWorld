#!/usr/bin/env python3
"""Regenerate the PRA-Field pilot's TextWorld games and rerun the agent."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
# seed, ingredients, rooms, open, limit capacity, split
GROUPS={
 'development':[(41,1,6,False,False,None)]+[(s,n,r,True,False,None) for s,n,r in [(51,1,6),(52,1,6),(53,2,6),(54,2,6),(55,2,9),(56,2,9),(57,2,9),(58,2,12)]],
 'evaluation':[(s,n,r,True,False,None) for s,n,r in [(61,1,6),(62,2,9),(63,2,12),(64,3,9),(65,3,12),(66,3,12)]],
 'capacity_development':[(s,3,12,True,True,'test') for s in (71,72,73)],
 'capacity_evaluation':[(s,3,12,True,True,'test') for s in (74,75,76)]}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--group',choices=['all',*GROUPS],default='evaluation')
 p.add_argument('--games-dir',type=Path,default=HERE/'generated_games')
 p.add_argument('--results-dir',type=Path,default=HERE/'reproduced_results')
 p.add_argument('--tw-make',default=shutil.which('tw-make'))
 a=p.parse_args()
 if not a.tw_make: p.error('tw-make not found; install textworld==1.8.0 first')
 a.games_dir.mkdir(parents=True,exist_ok=True); a.results_dir.mkdir(parents=True,exist_ok=True)
 groups=GROUPS if a.group=='all' else {a.group:GROUPS[a.group]}
 for group, specs in groups.items():
  paths=[]
  for seed,n,rooms,opened,drop,split in specs:
   filename=('test.z8' if seed==41 else f'game-{seed}.z8' if group=='development' else f'holdout-{seed}.z8' if group=='evaluation' else f'drop-{seed}.z8' if group=='capacity_development' else f'drop-holdout-{seed}.z8')
   path=a.games_dir/filename
   if not path.exists():
    command=[a.tw_make,'tw-cooking','--recipe',str(n),'--take',str(n),'--go',str(rooms),'--cook','--cut','--seed',str(seed),'--output',str(path),'--format','z8']
    if opened: command.append('--open')
    if drop: command.append('--drop')
    if split: command.extend(['--split',split])
    subprocess.run(command,check=True)
   paths.append(str(path))
  command=[sys.executable,str(HERE/'pra_textworld.py'),*paths]
  subprocess.run([*command,'--output',str(a.results_dir/(group+'.json'))],check=True)
  if group=='evaluation':
   subprocess.run([*command,'--no-memory','--output',str(a.results_dir/'target_recall_ablation.json')],check=True)
   subprocess.run([*command,'--exact','--output',str(a.results_dir/'direct_assignment_baseline.json')],check=True)

if __name__=='__main__': main()
