"""Run with python3 -m unittest discover -s benchmarks/compare."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import placement


class PlacementTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(engine='cuberel', variant=v, run=i, correct=True, peak_device=0, ms=ms)
            for (v, i), ms in zip([(0, 1), (0, 2), (1, 1), (1, 2), (2, 1), (2, 2)],
                                  [100, 1, 40, 2, 20, 3])
        ]
        self.status = dict(kind='process', exit=0, samples=6)

    def test_cpu_control(self):
        rows = self.rows + [dict(r, engine='datafusion') for r in self.rows]
        self.assertTrue(placement.validate(rows, self.status, 'cpu', False))
        self.assertFalse(placement.validate(rows[:-1], self.status, 'cpu', False))
        rows[4]['peak_device'] = 1
        self.assertFalse(placement.validate(rows, self.status, 'cpu', False))

    def test_connection(self):
        status = dict(self.status, device='metal', shared={'resources': {'completed_requests': 0}})
        # An active Metal runtime can leave the entire query on CPU.
        self.assertTrue(placement.validate(self.rows, status, 'auto', True))
        status.update(device='cpu', explained_nodes=[[], [], []])
        self.assertFalse(placement.validate(self.rows, status, 'auto', True))
        self.assertTrue(placement.validate(self.rows, status, 'cpu', True))
        status['shared']['resources']['completed_requests'] = 1
        self.assertFalse(placement.validate(self.rows, status, 'cpu', True))

    def test_summary_requires_pairs_and_uses_first_variants(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as output:
            out = Path(temp)
            args = dict(queries='1', rounds=1, connect=True)
            (out / 'meta.json').write_text(json.dumps(dict(args=args)))
            records = []
            for mode, device in [('cpu', 'cpu'), ('auto', 'metal')]:
                status = dict(self.status, device=device, explained_nodes=[[], [], []],
                              shared={'resources': {'completed_requests': 0}})
                records.extend(dict(r, mode=mode, q=1, round=0) for r in [*self.rows, status])

            def summarize(rows):
                (out / 'raw.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
                placement.summarize(out)

            summarize(records)
            self.assertEqual(output.getvalue().splitlines()[1].split()[2:5], ['100.0', '30.0', '166.0'])
            for invalid in [records[:7], records[:-1], records + [records[-1]],
                            [dict(records[0], correct=False), *records[1:]],
                            [dict(records[0], ms=float('nan')), *records[1:]],
                            [dict(records[0], ok=False), *records[1:]],
                            [records[1], *records[1:]]]:
                with self.assertRaises(ValueError):
                    summarize(invalid)


if __name__ == '__main__':
    unittest.main()
