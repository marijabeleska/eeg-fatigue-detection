"""Canonical MPD-DF electrode layouts used by preprocessing and benchmarks."""

from __future__ import annotations


# Ordered exactly as stored in every audited MPD-DF EDF file.
MPD_EDF_32_CHANNELS = (
    "Fp1",
    "Fz",
    "F3",
    "F7",
    "FT9",
    "FC5",
    "FC1",
    "C3",
    "T7",
    "TP9",
    "CP5",
    "CP1",
    "Pz",
    "P3",
    "P7",
    "O1",
    "Oz",
    "O2",
    "P4",
    "P8",
    "TP10",
    "CP6",
    "CP2",
    "Cz",
    "C4",
    "T8",
    "FT10",
    "FC6",
    "FC2",
    "F4",
    "F8",
    "Fp2",
)

# Prespecified, symmetric, spatially distributed reduced montage. It contains
# the original C3/C4/O1/O2 configuration and covers frontal, temporal, central,
# parietal and occipital regions. Do not select channels using test results.
MPD_EXPANDED_16_CHANNELS = (
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T7",
    "C3",
    "C4",
    "T8",
    "P3",
    "Pz",
    "P4",
    "O1",
    "O2",
)

COMMON_CHANNEL_CONFIGURATIONS: dict[str, tuple[str, ...]] = {
    "O1": ("O1",),
    "O1-O2": ("O1", "O2"),
    "C3-C4-O1-O2": ("C3", "C4", "O1", "O2"),
}
MPD_CHANNEL_CONFIGURATIONS: dict[str, tuple[str, ...]] = {
    **COMMON_CHANNEL_CONFIGURATIONS,
    "MPD-16CH": MPD_EXPANDED_16_CHANNELS,
}

# Official LaBraM standard_1020 order. Model indices are one-based because
# position 0 is reserved for the CLS token.
LABRAM_STANDARD_1020 = (
    "FP1", "FPZ", "FP2", "AF9", "AF7", "AF5", "AF3", "AF1", "AFZ",
    "AF2", "AF4", "AF6", "AF8", "AF10", "F9", "F7", "F5", "F3",
    "F1", "FZ", "F2", "F4", "F6", "F8", "F10", "FT9", "FT7",
    "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8",
    "FT10", "T9", "T7", "C5", "C3", "C1", "CZ", "C2", "C4",
    "C6", "T8", "T10", "TP9", "TP7", "CP5", "CP3", "CP1",
    "CPZ", "CP2", "CP4", "CP6", "TP8", "TP10", "P9", "P7",
    "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "P10",
    "PO9", "PO7", "PO5", "PO3", "PO1", "POZ", "PO2", "PO4",
    "PO6", "PO8", "PO10", "O1", "OZ", "O2", "O9", "CB1",
    "CB2", "IZ", "O10", "T3", "T5", "T4", "T6", "M1", "M2",
    "A1", "A2",
)
LABRAM_POSITION_INDEX = {
    channel: LABRAM_STANDARD_1020.index(channel.upper()) + 1
    for channel in MPD_EDF_32_CHANNELS
}


def validate_montages() -> None:
    if len(MPD_EDF_32_CHANNELS) != 32 or len(set(MPD_EDF_32_CHANNELS)) != 32:
        raise ValueError("MPD 32-channel montage must contain 32 unique channels")
    if len(MPD_EXPANDED_16_CHANNELS) != 16:
        raise ValueError("MPD expanded montage must contain exactly 16 channels")
    if len(set(MPD_EXPANDED_16_CHANNELS)) != 16:
        raise ValueError("MPD expanded montage contains duplicate channels")
    missing = set(MPD_EXPANDED_16_CHANNELS) - set(MPD_EDF_32_CHANNELS)
    if missing:
        raise ValueError(f"16-channel montage is missing from EDF layout: {missing}")
    if not {"C3", "C4", "O1", "O2"}.issubset(MPD_EXPANDED_16_CHANNELS):
        raise ValueError("16-channel montage must contain the original four channels")


validate_montages()
