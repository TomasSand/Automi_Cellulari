import mne
import yasa
from brainflow import DataFilter, DetrendOperations, FilterTypes, WaveletTypes, WaveletDenoisingTypes, ThresholdTypes, \
    WaveletExtensionTypes, NoiseEstimationLevelTypes
from mne import compute_raw_covariance
from mne.preprocessing import EOGRegression
from scipy.signal import welch
from mne.preprocessing import Xdawn
import asrpy
import numpy as np


def preprocessing(data):
    # data = np.load('test_data.npy')
    exg_channels = [0, 1, 2, 3]
    sampling_rate = 256
    for count, channel in enumerate(exg_channels):
        # plot timeseries
        DataFilter.detrend(data[channel], DetrendOperations.CONSTANT.value)
        DataFilter.perform_bandpass(data[channel], sampling_rate, 1.0, 30.0, 2,
                                    FilterTypes.BUTTERWORTH.value, 0)
        DataFilter.perform_bandstop(data[channel], sampling_rate, 48.0, 52.0, 2,
                                    FilterTypes.BUTTERWORTH.value, 0)
        DataFilter.perform_bandstop(data[channel], sampling_rate, 58.0, 62.0, 2,
                                    FilterTypes.BUTTERWORTH.value, 0)

    data = data * 1e-6  # BrainFlow returns uV, convert to V for MNE
    ch_names = ['AF3', 'P9', 'P10', 'AF4']
    ch_types = ['eeg', 'eeg', 'eeg', 'eeg']
    sfreq = 256.0
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info)
    raw.set_montage('standard_1020')
    # raw.plot()
    # raw.filter(l_freq=1, h_freq=30)

    onset_fake = np.arange(start=0, stop=raw.times.max(), step=0.5)
    duration_fake = 0.01
    marker_fake = ['fake_marker'] * len(onset_fake)
    fake_annotation = mne.Annotations(onset=onset_fake,
                                      duration=duration_fake,
                                      description=marker_fake,
                                      orig_time=raw.info['meas_date'])

    raw.set_annotations(fake_annotation)  # add to existing
    # raw.plot()

    eog_channels = ["AF3", 'AF4']
    raw.set_channel_types({ch: "eog" for ch in eog_channels})

    flat_criteria = dict(eeg=1e-6)
    stronger_reject_criteria = dict(eog=100e-6)

    events, event_dict = mne.events_from_annotations(raw)
    event_dict_3 = {'fake_marker': 1}
    epochs = mne.Epochs(raw, events, tmin=0, tmax=0.49,
                        reject=stronger_reject_criteria,
                        flat=flat_criteria,
                        event_id=event_dict_3, baseline=None, preload=True)

    # epochs.plot()

    data = epochs['fake_marker'].to_data_frame()
    data = data[['AF3', 'P9', 'P10', 'AF4']]
    data = data.to_numpy().T
    data = data * 1e-6
    ch_names = ['AF3', 'P9', 'P10', 'AF4']
    ch_types = ['eeg'] * 4
    sfreq = 256
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info)
    raw.set_montage('standard_1020')

    no_eog_channels = ["AF3", 'AF4']
    # raw.set_channel_types({ch: "eeg" for ch in no_eog_channels})
    epochs.set_channel_types({ch: "eeg" for ch in no_eog_channels})

    # Estimates signal covariance
    signal_cov = compute_raw_covariance(raw)

    # Xdawn instance
    xd = Xdawn(n_components=2, signal_cov=signal_cov)

    # Fit xdawn
    xd.fit(epochs)
    epochs = xd.apply(epochs)

    data = epochs['fake_marker'].to_data_frame()
    data = data[['AF3', 'P9', 'P10', 'AF4']]
    data = data.to_numpy().T
    data = data * 1e-6

    ch_names = ['AF3', 'P9', 'P10', 'AF4']
    ch_types = ['eeg'] * 4
    sfreq = 256
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info)
    raw.set_montage('standard_1020')


    # asr = asrpy.ASR(sfreq=raw.info["sfreq"], cutoff=30)
    # asr.fit(raw)
    # raw = asr.transform(raw)

    return raw


def extract_band(raw):
    sfreq = raw.info['sfreq']
    data = raw.get_data() * 1e6

    win = int(4 * sfreq)  # Window size is set to 4 seconds
    freqs, psd = welch(data, sfreq, nperseg=win, axis=-1)

    bands = [(1, 4, 'Delta'), (4, 8, 'Theta'), (8, 12, 'Alpha'),
             (12, 16, 'Sigma'), (16, 30, 'Beta')]

    # Calculate the bandpower on 3-D PSD array
    bandpower = yasa.bandpower_from_psd_ndarray(psd, freqs, bands)

    return bandpower
