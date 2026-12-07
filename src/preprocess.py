"""preprocess.py - filter, resample, epoch, normalise one subject (Member A)."""
import os
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

TARGET_SFREQ = 100
EPOCH_SEC = 30
BAND = (0.5, 35.0)
CLIP_LIMIT = 24.99     # uV; the file's physical range is +-25 uV


def bandpass(data, sfreq, low=BAND[0], high=BAND[1], order=4):
    sos = butter(order, [low, high], btype='bandpass', fs=sfreq, output='sos')
    return sosfiltfilt(sos, data, axis=1)


def preprocess_subject(d):
    data = d['data']
    sfreq = d['sfreq']
    labels = d['labels']
    n = labels.size
    n_ch = data.shape[0]
    spe_in = int(EPOCH_SEC * sfreq)

    # flag epochs with clipped samples, checked on the raw signal
    raw_ep = data[:, : n * spe_in].reshape(n_ch, n, spe_in)
    lim = np.asarray(d['clip_limits'])[:, None, None] * 0.999
    clipped = (np.abs(raw_ep) >= lim).any(axis=2).any(axis=0)
    del raw_ep

    # zero-phase band-pass, then resample to 100 Hz
    x = bandpass(data, sfreq)
    x = resample_poly(x, up=TARGET_SFREQ, down=int(sfreq), axis=1)

    # per-channel z-score over the whole night
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    x = (x - mean) / std

    # cut into 30 s epochs: (n_epochs, n_channels, 3000)
    spe_out = int(EPOCH_SEC * TARGET_SFREQ)
    if x.shape[1] < n * spe_out:
        raise ValueError(d['subject_id'] + ': signal shorter than labels')
    x = x[:, : n * spe_out].reshape(n_ch, n, spe_out)
    epochs = np.transpose(x, (1, 0, 2)).astype(np.float32)

    return {
        'subject_id': d['subject_id'],
        'group': d['group'],
        'epochs': epochs,
        'ch_names': d['ch_names'],
        'labels': labels,
        'labels_expert2': d['labels_expert2'],
        'clipped': clipped,
        'sfreq': TARGET_SFREQ,
    }


def save_subject(out, folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, out['subject_id'] + '.npz')
    l2 = out['labels_expert2']
    if l2 is None:
        l2 = np.full(out['labels'].shape, -1, dtype=np.int8)
    np.savez_compressed(
        path,
        epochs=out['epochs'],
        ch_names=np.array(out['ch_names']),
        labels=out['labels'],
        labels_expert2=l2,
        clipped=out['clipped'],
        sfreq=np.array(out['sfreq']),
        subject_id=np.array(out['subject_id']),
        group=np.array(out['group']),
    )
    return path
