import copy
import json
from pathlib import Path
import tempfile
import unittest

import study
from test_import_trace import fixture


class StudyTests(unittest.TestCase):
    def test_nearest_rank_and_preserved_process_selection(self):
        self.assertEqual(study.p50([10,30,20,40]),20)
        sample,raw=fixture()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            runs=[]
            for repeat,warm in [(1,30_000),(2,40_000),(3,25_000)]:
                for mode in ['dormant','capture']:
                    first=copy.deepcopy(sample);first.update(id='first',phase='first',wall_ns=50_000)
                    actual=copy.deepcopy(sample);actual.update(id='warm',phase='warm',wall_ns=warm)
                    app=dict(format='cuberel-timeline-v1',metadata={},samples=[first,actual])
                    prefix=f'r{repeat}-{mode}'
                    (root/(prefix+'.app.json')).write_text(json.dumps(app))
                    if mode=='capture':
                        second=copy.deepcopy(raw);second['sample']=1
                        (root/(prefix+'.runtime.jsonl')).write_text(json.dumps(raw)+'\n'+json.dumps(second)+'\n')
                    runs.append(dict(repeat=repeat,mode=mode,status='validated',first_wall_ns=50_000,warm_p50_wall_ns=warm))
            receipt=dict(runs=runs,warm=1,repeats=3,binary='/unavailable/old/binary',binary_sha256='same',binary_sha256_after='same')
            (root/'receipt.json').write_text(json.dumps(receipt))
            study.analyze(root)
            timeline=json.loads((root/'timeline.json').read_text())
            self.assertEqual(timeline['metadata']['default_sample_id'],'r1-capture-warm')
            self.assertEqual(len(timeline['samples']),2,'only the chosen process; all other process pages retained')
            self.assertEqual(timeline['samples'][1]['wall_ns'],30_000)
            self.assertTrue((root/'r3-capture.timeline.json').is_file())
            # Analyze requires no original machine, binary or GPU, but rejects a fabricated percentile.
            receipt['runs'][0]['warm_p50_wall_ns']=1
            (root/'receipt.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'percentile'):study.analyze(root)


if __name__=='__main__':unittest.main()
