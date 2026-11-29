"""Keep metadata hashes stable and input validation active under Python -O."""

import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from compiler.common.artifacts import ROOT, canonical_json, is_fresh_output_dir, json_sha256


class ArtifactHelpers(unittest.TestCase):
    def test_metadata_hash_preserves_canonical_encoding(self):
        metadata = {"z": [None, True, -0.0, 1.25], "name": "紫霄", "a": {"right": 2, "left": 1}}
        expected = '{"a":{"left":1,"right":2},"name":"\\u7d2b\\u9704","z":[null,true,-0.0,1.25]}'
        self.assertEqual(canonical_json(metadata), expected)
        self.assertEqual(
            json_sha256(metadata), hashlib.sha256(expected.encode("utf-8")).hexdigest()
        )
        reordered = {"a": {"left": 1, "right": 2}, "name": "紫霄", "z": metadata["z"]}
        self.assertEqual(json_sha256(metadata), json_sha256(reordered))

    def test_input_validation_survives_optimized_python(self):
        code = (
            "from compiler.common.artifacts import require\n"
            "assert False, 'this assertion is removed under -O'\n"
            "require(False, 'invalid archive checksum')\n"
        )
        result = subprocess.run(
            [sys.executable, "-O", "-c", code], cwd=ROOT, capture_output=True, text=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ValueError: invalid archive checksum", result.stderr)

    def test_is_fresh_output_dir_accepts_absent_or_empty_and_rejects_occupied(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            absent = root / "absent"
            empty = root / "empty"
            empty.mkdir()
            populated = root / "populated"
            populated.mkdir()
            regular = populated / "keep.txt"
            regular.write_text("preserve")
            link_to_empty = root / "link-empty"
            link_to_empty.symlink_to(empty, target_is_directory=True)
            dangling_link = root / "link-dangling"
            dangling_link.symlink_to(absent)

            for path in (absent, empty, str(absent), str(empty)):
                with self.subTest(fresh=path):
                    self.assertTrue(is_fresh_output_dir(path))
            for path in (populated, regular, link_to_empty, dangling_link):
                with self.subTest(occupied=path):
                    self.assertFalse(is_fresh_output_dir(path))


if __name__ == "__main__":
    unittest.main()
