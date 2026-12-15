from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from evaluation_protocol import choose_validation_group  # noqa: E402


class FigshareDrivingSplitTests(unittest.TestCase):
    def test_27_fold_rotation_is_balanced_and_excludes_test(self) -> None:
        counts = {
            f"{index:02d}": (100 + index, 80 + index)
            for index in range(1, 28)
        }
        uses: Counter[str] = Counter()
        for test_subject in sorted(counts):
            validation = choose_validation_group(
                counts,
                test_subject,
                group_size=5,
                min_group_class_windows=100,
                prior_validation_uses=uses,
            )
            self.assertEqual(len(validation), 5)
            self.assertNotIn(test_subject, validation)
            uses.update(validation)
        self.assertEqual(sum(uses.values()), 27 * 5)
        self.assertLessEqual(max(uses.values()) - min(uses.values()), 2)


if __name__ == "__main__":
    unittest.main()
