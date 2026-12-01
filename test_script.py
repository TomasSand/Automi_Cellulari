import time
import numpy as np
import mne
import pandas as pd
import matplotlib.pyplot as plt
from brainflow import DataFilter, AggOperations, WaveletTypes, WaveletDenoisingTypes, ThresholdTypes, \
    WaveletExtensionTypes, NoiseEstimationLevelTypes, BrainFlowInputParams, BoardIds, BoardShim, LogLevels, NoiseTypes, \
    DetrendOperations, FilterTypes, WindowOperations
from mne import compute_raw_covariance
from mne.preprocessing import Xdawn, create_eog_epochs, compute_proj_eog
from mne.viz import plot_epochs_image
import spkit as sp
from spkit.data import load_data

data = np.load('data_test.npy')
data = data[1:5]
# eeg_channels = [0, 1, 2, 3, 4, 5, 6, 7]
eeg_channels = [0, 1, 2, 3]
sampling_rate = 256

# df = pd.DataFrame(np.transpose(data))
# df[eeg_channels].plot(subplots=True)

for k in range(1):
    for count, channel in enumerate(eeg_channels):
        DataFilter.detrend(data[channel], DetrendOperations.CONSTANT.value)
        DataFilter.perform_bandpass(data[channel], sampling_rate, 1.0, 45.0, 2,
                                    FilterTypes.BUTTERWORTH.value, 0)
        DataFilter.perform_bandstop(data[channel], sampling_rate, 48.0, 52.0, 2,
                                    FilterTypes.BUTTERWORTH.value, 0)
        DataFilter.perform_bandstop(data[channel], sampling_rate, 58.0, 62.0, 2,
                                    FilterTypes.BUTTERWORTH.value, 0)
    data = data * 1e-6
    ch_names = ['AF3', 'P9', 'P10', 'AF4']
    ch_types = ['eeg', 'eeg', 'eeg', 'eeg']
    sfreq = 256.0
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info)
    raw.set_montage('standard_1020')
    eog_channels = ["AF3", 'AF4']
    raw.set_channel_types({ch: "eog" for ch in eog_channels})
    # raw.plot()
    eog_evoked = create_eog_epochs(raw).average(picks='all')
    eog_evoked.apply_baseline((None, None))
    eog_projs, _ = compute_proj_eog(raw, n_eeg=1, reject=None,
                                    no_proj=True)
    raw.add_proj(eog_projs)
    no_eog_channels = ["AF3", 'AF4']
    raw.set_channel_types({ch: "eog" for ch in no_eog_channels})
    # raw.plot()
    raw_2 = raw.copy(proj=True)

df = pd.DataFrame(np.transpose(data))
df[eeg_channels].plot(subplots=True)


raw.plot()

df = pd.DataFrame(np.transpose(data_test))
df[eeg_channels].plot(subplots=True)
