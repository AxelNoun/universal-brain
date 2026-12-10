# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import mne
import numpy as np
import pytest
import torch

from . import launch
from .processor import Processor


def test_processor_windows() -> None:
    names = ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P3", "P4"]
    info = mne.create_info(names, 250.0, "eeg")
    signal = 1e-5 * np.random.default_rng(0).standard_normal((len(names), 250 * 60))
    raw = mne.io.RawArray(signal, info, verbose=False).set_montage("colin27_1020")
    tokenizer = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    processor = Processor.from_tokenizer(tokenizer["tokenizers"]["eeg"])
    whole = processor(raw)["x"]
    inputs = processor(raw, starts=[1.0, 5.5], duration=2.0)
    assert inputs["x"].shape == (2, len(names), 400)
    assert inputs["channel_positions"].shape == (2, len(names), 3)
    torch.testing.assert_close(inputs["x"][1], whole[0, :, 1100:1500])
    torch.testing.assert_close(processor(raw, duration=2.0)["x"], whole[:, :, :400])


@pytest.mark.parametrize(
    "offset,starts,duration",
    [
        (0.0, [-1.0], 2.0),  # before the first sample
        (0.0, [0.0, 59.0], 2.0),  # past the last sample
        (0.0, None, 61.0),  # longer than the recording
        (5.0, [54.0], 2.0),  # past the last sample once the extractor's offset is added
    ],
)
def test_processor_windows_outside_recording(
    offset: float, starts: list[float] | None, duration: float
) -> None:
    names = ["Fz", "Cz", "Pz", "Oz"]
    info = mne.create_info(names, 250.0, "eeg")
    signal = 1e-5 * np.random.default_rng(0).standard_normal((len(names), 250 * 60))
    raw = mne.io.RawArray(signal, info, verbose=False).set_montage("colin27_1020")
    tokenizer = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    eeg = tokenizer["tokenizers"]["eeg"]
    processor = Processor.from_tokenizer(
        {**eeg, "extractor": {**eeg["extractor"], "offset": offset}}
    )
    with pytest.raises(ValueError, match="outside the recording"):
        processor(raw, starts=starts, duration=duration)
    processor(raw, starts=[58.0 - offset], duration=2.0)  # the last full window
