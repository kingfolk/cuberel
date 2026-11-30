import importlib.util
from pathlib import Path
import tempfile
import unittest

_spec = importlib.util.spec_from_file_location("runtime_prepare", Path(__file__).with_name("prepare.py"))
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)


class PinnedReplacementTests(unittest.TestCase):
    def test_replacement_is_exact_and_does_not_overwrite_on_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "source.rs"
            target.write_text("before\nneedle\nafter\n")
            prepare.replace(root, "source.rs", "needle", "instrumented")
            self.assertEqual(target.read_text(), "before\ninstrumented\nafter\n")
            for original in ("missing", "needle needle"):
                target.write_text(original)
                with self.assertRaisesRegex(ValueError, "exactly one pinned match"):
                    prepare.replace(root, "source.rs", "needle", "replacement")
                self.assertEqual(target.read_text(), original)

    def test_protocol_revisions_are_fixed(self):
        self.assertEqual(prepare.PIN, "5037c0639ce3b1205392bdbe43dcf25e2ea09e29")
        self.assertEqual(prepare.BASE, "9fb65ef34e51ff46a917e49fb46c690a2bd769dc")


if __name__ == "__main__":
    unittest.main()
