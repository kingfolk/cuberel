#!/usr/bin/env python3
"""Verify source/lock equivalence and bind the current stock/probe binaries."""
import argparse
import importlib.util
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'runtime_attribution'))
_spec=importlib.util.spec_from_file_location('legacy_verify',HERE.parent/'runtime_attribution/verify_build.py')
legacy=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(legacy)
BASE='f9a1b0bcf6f8113441c397df30297c725778056c'
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('prepared','stock-repo','stock-binary','probe-binary'):p.add_argument('--'+name,required=True,type=Path)
 a=p.parse_args()
 if legacy.sha256(a.stock_binary)!='4f8c8cfd978bb89e3ac877b141d0968f3fcc520fc9ce3308a2ceccbbbfce074c':
  raise ValueError('stock binary differs from immutable bitmap baseline')
 legacy.verify(a.prepared.resolve(),a.stock_repo.resolve(),a.stock_binary.resolve(),a.probe_binary.resolve(),baseline=BASE)
 import json
 target=a.prepared/'verified-build.json';identity=json.loads(target.read_text())
 identity['stock_origin_revision']='ac6411cbacdfdc80c3959a090a6eba71f0d4288a'
 identity['analysis_sha256']={name:legacy.sha256(path) for name,path in {
  'host_study.py':HERE.parent/'runtime_attribution/study.py',
  'native.py':HERE/'native.py','sql_candidate_comparison.py':HERE.parent/'sql_candidate_comparison.py'}.items()}
 target.write_text(json.dumps(identity,indent=2)+'\n')
