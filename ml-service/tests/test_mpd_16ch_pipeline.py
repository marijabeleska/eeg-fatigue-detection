from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ML_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ML_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from benchmark_eegnet_fair_loso import (  # noqa: E402
    CHANNEL_CONFIGURATIONS as EEGNET_COMMON_CONFIGURATIONS,
    MPD_CHANNEL_CONFIGURATIONS as EEGNET_MPD_CONFIGURATIONS,
)
from benchmark_labram_finetune_grouped_cv import (  # noqa: E402
    CHANNEL_CONFIGURATIONS as LABRAM_COMMON_CONFIGURATIONS,
    MPD_CHANNEL_CONFIGURATIONS as LABRAM_MPD_CONFIGURATIONS,
)
from mpd_montages import (  # noqa: E402
    LABRAM_POSITION_INDEX,
    MPD_EDF_32_CHANNELS,
    MPD_EXPANDED_16_CHANNELS,
)
from preprocess_labram_subject import paths as labram_paths  # noqa: E402
from verify_mpd_16ch_preprocessing import load_and_validate  # noqa: E402


class MPD16ChannelPipelineTest(unittest.TestCase):
    def test_fixed_montage_is_valid_and_contains_original_channels(self) -> None:
        self.assertEqual(len(MPD_EDF_32_CHANNELS), 32)
        self.assertEqual(len(set(MPD_EDF_32_CHANNELS)), 32)
        self.assertEqual(len(MPD_EXPANDED_16_CHANNELS), 16)
        self.assertEqual(len(set(MPD_EXPANDED_16_CHANNELS)), 16)
        self.assertTrue(
            set(MPD_EXPANDED_16_CHANNELS).issubset(MPD_EDF_32_CHANNELS)
        )
        self.assertTrue(
            {"C3", "C4", "O1", "O2"}.issubset(MPD_EXPANDED_16_CHANNELS)
        )

    def test_labram_positions_match_official_indexing(self) -> None:
        expected = {
            "Fp1": 1,
            "Fp2": 3,
            "F7": 16,
            "F3": 18,
            "Fz": 20,
            "F4": 22,
            "F8": 24,
            "T7": 38,
            "C3": 40,
            "C4": 44,
            "T8": 46,
            "P3": 62,
            "Pz": 64,
            "P4": 66,
            "O1": 81,
            "O2": 83,
        }
        self.assertEqual(
            {channel: LABRAM_POSITION_INDEX[channel] for channel in expected},
            expected,
        )

    def test_mpd_only_configuration_does_not_leak_into_shared_choices(self) -> None:
        self.assertNotIn("MPD-16CH", EEGNET_COMMON_CONFIGURATIONS)
        self.assertNotIn("MPD-16CH", LABRAM_COMMON_CONFIGURATIONS)
        self.assertEqual(
            EEGNET_MPD_CONFIGURATIONS["MPD-16CH"],
            MPD_EXPANDED_16_CHANNELS,
        )
        self.assertEqual(
            LABRAM_MPD_CONFIGURATIONS["MPD-16CH"],
            MPD_EXPANDED_16_CHANNELS,
        )

    def test_labram_output_filename_depends_on_channel_count(self) -> None:
        _, _, npz_path, metadata_path = labram_paths(
            "01", Path("output"), 16, 5.0, 200.0
        )
        self.assertEqual(npz_path.name, "eeg_windows_16ch_5s_200hz_uv.npz")
        self.assertEqual(
            metadata_path.name,
            "eeg_windows_16ch_5s_200hz_uv_metadata.csv",
        )

    def test_verifier_accepts_well_formed_eegnet_file(self) -> None:
        with tempfile.TemporaryDirectory(
            dir=ML_ROOT.parent
        ) as temporary_directory:
            path = Path(temporary_directory) / "eeg_windows_16ch_5s.npz"
            labels = np.asarray([0, 1], dtype=np.int8)
            np.savez_compressed(
                path,
                X=np.zeros((2, 16, 640), dtype=np.float32),
                y=labels,
                raw_labels=labels,
                start_seconds=np.asarray([0.0, 5.0], dtype=np.float32),
                quality_flags=np.zeros(2, dtype=np.uint8),
                channels=np.asarray(MPD_EXPANDED_16_CHANNELS),
                sampling_rate=np.asarray(128.0, dtype=np.float32),
                window_seconds=np.asarray(5.0, dtype=np.float32),
                subject_id=np.asarray("01"),
            )
            path.with_name(f"{path.stem}_metadata.csv").write_text(
                "subject_id,window_index\n01,0\n",
                encoding="utf-8",
            )
            data = load_and_validate(path, "01", "eegnet")
            self.assertEqual(data["X"].shape, (2, 16, 640))


if __name__ == "__main__":
    unittest.main()
