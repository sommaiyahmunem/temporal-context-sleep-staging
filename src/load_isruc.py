"""load_isruc.py - load one ISRUC-Sleep subject (Member A)."""
import os
import shutil
import numpy as np
import mne

DRIVE_ROOTS = {
    'C3': '/content/drive/MyDrive/ISRUC-Sleep-III',   # healthy
    'C1': '/content/drive/MyDrive/ISRUC-Sleep-I',     # patients
}
GROUPS = {'C3': 'healthy', 'C1': 'patient'}
TMP_DIR = '/content/raw'
EPOCH_SEC = 30
SCALP_CHANNELS = ['F3-A2', 'C3-A2', 'O1-A2', 'F4-A1', 'C4-A1', 'O2-A1']
# some subjects label the same electrodes with M1/M2 instead of A1/A2
ALT_NAMES = {
    'F3-A2': 'F3-M2', 'C3-A2': 'C3-M2', 'O1-A2': 'O1-M2',
    'F4-A1': 'F4-M1', 'C4-A1': 'C4-M1', 'O2-A1': 'O2-M1',
}
LABEL_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}   # ISRUC code -> our code (4 = REM)
CLASS_NAMES = ['W', 'N1', 'N2', 'N3', 'REM']


def subject_id(cohort, number):
    return f'{cohort}_{number:02d}'


def read_labels(path):
    with open(path) as f:
        codes = [int(line.strip()) for line in f if line.strip() != '']
    unknown = set(codes) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f'Unknown label codes {unknown} in {path}')
    return np.array([LABEL_MAP[c] for c in codes], dtype=np.int8)


def find_channels(ch_names):
    """Return the file's own names for the six scalp channels."""
    actual, missing = [], []
    for c in SCALP_CHANNELS:
        if c in ch_names:
            actual.append(c)
        elif ALT_NAMES[c] in ch_names:
            actual.append(ALT_NAMES[c])
        else:
            missing.append(c)
    return actual, missing


def read_phys_max(path, names):
    """Physical max (in uV) of the named channels, read from the EDF header."""
    with open(path, 'rb') as f:
        h = f.read(256)
        ns = int(h[252:256])
        lab = f.read(ns * 16)
        f.read(ns * 80)
        dim = f.read(ns * 8)
        f.read(ns * 8)
        pmax = f.read(ns * 8)
    info = {}
    for i in range(ns):
        nm = lab[i*16:(i+1)*16].decode(errors='ignore').strip()
        un = dim[i*8:(i+1)*8].decode(errors='ignore').strip()
        mx = float(pmax[i*8:(i+1)*8].decode().strip())
        info[nm] = mx * {'uV': 1.0, 'mV': 1e3, 'V': 1e6}.get(un, 1.0)
    return np.array([info[n] for n in names])


def load_subject(cohort, number, root=None):
    root = root or DRIVE_ROOTS[cohort]
    folder = os.path.join(root, str(number))
    sid = subject_id(cohort, number)

    # copy the .rec to Colab's temporary disk under an .edf name
    os.makedirs(TMP_DIR, exist_ok=True)
    edf_path = os.path.join(TMP_DIR, sid + '.edf')
    if not os.path.exists(edf_path):
        shutil.copy(os.path.join(folder, f'{number}.rec'), edf_path)

    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose='ERROR')
    actual, missing = find_channels(raw.ch_names)
    if missing:
        msg = sid + ': missing channels ' + str(missing)
        msg += '; found ' + str(raw.ch_names)
        raise ValueError(msg)
    naming = 'A' if actual[0] == SCALP_CHANNELS[0] else 'M'
    clip_limits = read_phys_max(edf_path, actual)
    raw.pick(actual)
    raw.reorder_channels(actual)
    rename = {a: c for a, c in zip(actual, SCALP_CHANNELS) if a != c}
    if rename:
        raw.rename_channels(rename)
    raw.load_data(verbose='ERROR')
    data = raw.get_data() * 1e6          # volts -> microvolts
    sfreq = raw.info['sfreq']

    labels1 = read_labels(os.path.join(folder, f'{number}_1.txt'))
    p2 = os.path.join(folder, f'{number}_2.txt')
    labels2 = read_labels(p2) if os.path.exists(p2) else None

    samples_per_epoch = int(EPOCH_SEC * sfreq)
    n_signal = data.shape[1] // samples_per_epoch
    n = min(n_signal, len(labels1))
    if n != n_signal or n != len(labels1):
        warn = 'WARNING ' + sid
        warn += ': signal epochs=' + str(n_signal)
        warn += ', label epochs=' + str(len(labels1))
        warn += ', using ' + str(n)
        print(warn)
    data = data[:, : n * samples_per_epoch]
    labels1 = labels1[:n]
    if labels2 is not None:
        labels2 = labels2[:n]

    return {
        'subject_id': sid,
        'group': GROUPS[cohort],
        'data': data,                    # (n_channels, n_samples), microvolts
        'ch_names': list(SCALP_CHANNELS),
        'channel_naming': naming,        # 'A' (A1/A2) or 'M' (M1/M2) in the file
        'sfreq': sfreq,
        'labels': labels1,               # Expert 1 = ground truth
        'labels_expert2': labels2,
        'n_epochs': n,
        'clip_limits': clip_limits,
    }
