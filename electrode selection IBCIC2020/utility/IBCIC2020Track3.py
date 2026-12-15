# -*- coding: utf-8 -*-
"""
Created on Tue Jun 17 13:33:48 2025

Load EEG trials from MATLAB files, convert them to MNE Epochs, and
save them as FIF files.

Last modified 20261005
"""

import logging
from pathlib import Path
import openpyxl
import pandas as pd
import mne
import numpy as np
import scipy.io as sio
import h5py
import sys
from contextlib import redirect_stdout
#%%

ROOT = Path('./')
SAVE_DIR = ROOT / '1_epoch_data/'
RAW_DATA_DIR = ROOT / "Track#3 Imagined speech classification"
FOLDER_NAME_LIST = ['Training set', 'Validation set', 'Test set']
NUM_SUBS=15   # Number of subjects
SUB_LIST=np.arange(1, NUM_SUBS+1) # Subject ID list
NUM_CHS = 64
SFREQ = 256
EVENT_ID = {"Hello": 0, "Help me": 1, "Stop": 2, "Thank you": 3, "Yes": 4}


#%%

def hdf5_cell_strings(ds):
    """
    Decode a MATLAB cell array of characters.

    Read cell references from an HDF5 dataset and decode each referenced
    character array into a Python string.

    Args:
        ds (h5py.Dataset): HDF5 dataset containing the MATLAB cell array.

    Returns:
        List[str]: Decoded strings.
    """
    raw = ds[()]
    strings = []
    for ref in raw.flat:
        arr = ds.file[ref][()]  # For example, a uint16 array
        # In a uint16 array, each element is a character code.
        try:
            s = ''.join(chr(c) for c in arr.flatten())
        except TypeError:
            # Decode the bytes directly if values are not numeric codes.
            s = arr.tobytes().decode('utf-16le', errors='ignore')
        strings.append(s)
    return strings


def hdf5_char_array(ds):
    """
    Decode a MATLAB character array.

    Decode a numeric or byte character array from an HDF5 dataset into
    a single Python string.

    Args:
        ds (h5py.Dataset): HDF5 dataset containing the character array.

    Returns:
        str: Decoded string.
    """
    arr = ds[()]
    # Numeric array (uint16)
    if np.issubdtype(arr.dtype, np.integer):
        return ''.join(chr(c) for c in arr.flatten())
    # Byte array (variable-length string)
    b = arr.tobytes()
    # MATLAB stores the text as UTF-16LE.
    return b.decode('utf-16le', errors='ignore').rstrip('\x00')


def load_test(folder_dir, sub_i, event_id, key='epo_test'):
    """
    Load test data and create an MNE EpochsArray.

    Load the test MAT/HDF5 file from the given directory, decode channel
    names, positions, data, and event labels, and return an EpochsArray.

    Args:
        folder_dir (str or Path): Directory containing the test data.
        sub_i (int): One-based subject ID.
        event_id (dict): Mapping of event names to IDs.
        key (str): MAT key for epoch data; defaults to 'epo_test'.

    Returns:
        mne.EpochsArray: Converted test epochs.

    Raises:
        IndexError: If the subject column is missing from the Answer Sheet.
    """
    matfile_path = Path(folder_dir) / f"Data_Sample{sub_i:02d}.mat"

    # 1. Open the file (closed automatically).
    with h5py.File(str(matfile_path), 'r') as mat_data:

        # 2. Read epoch data.
        epo = mat_data[key]
        mnt = mat_data['mnt']

        # 3. Read channel names (cell array).
        clab = hdf5_cell_strings(mnt['clab'])
        pos3d = np.asarray(mnt['pos_3d'][()], dtype=float)

        # MATLAB v7.3 / HDF5 may read (64, 3) as (3, 64).
        if pos3d.shape == (3, len(clab)):
            pos3d = pos3d.T
        
        if pos3d.shape != (len(clab), 3):
            raise ValueError(
                f"Unexpected pos3d shape: {pos3d.shape}; "
                f"expected ({len(clab)}, 3)"
            )
        # Check the original coordinate radii.
        original_radii = np.linalg.norm(pos3d, axis=1)
        
        print(
            "Original coordinate radii:",
            f"min={original_radii.min():.6f}, "
            f"median={np.median(original_radii):.6f}, "
            f"max={original_radii.max():.6f}"
        )
        
        # Target head-sphere radius in meters.
        target_radius = 0.095
        
        # Use one scale factor to preserve relative electrode geometry.
        source_radius = np.median(original_radii)
        scale = target_radius / source_radius
        
        pos3d_m = pos3d * scale

        # 4. Read the sampling rate and title.
        fs = float(epo['fs'][()].item())     # scalar
        title = hdf5_char_array(epo['title'])

        # 5. Read data arrays X, y, and t.
        #    Test X has shape (trials, ch, time).
        X = epo['x'][()]       # numpy array
        y = epo['y'][()]       # Test-set y is empty.
        t = epo['t'][()]       # ms

    # 6. Convert to the format required by MNE.
    data = X / 1e6                              # uV → V
    times = t.squeeze() / 1000.0                # ms → s

    # 7. Create info.
    info = mne.create_info(ch_names=clab, sfreq=fs, ch_types='eeg')
    info['description'] = title
    info['device_info'] = {'type': 'EEG', 'Model': 'BrainAmp'}
    # 8. Import montage coordinates.

    # a. Build ch_pos.
    ch_pos = {name: coord for name, coord in zip(clab, pos3d_m)}

    # b. Create DigMontage and attach it to info.
    montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame='head')

    # c. Set the montage after creating info.
    info.set_montage(montage)

    # 9. Build events.
    n_trials, _, n_times = data.shape
    trial_starts = np.arange(n_trials) * n_times

    answer_sheet_path = Path(folder_dir) / "Track3_Answer Sheet_Test.xlsx"
    df = pd.read_excel(answer_sheet_path, sheet_name='Track3', engine='openpyxl')

    if 2 * sub_i >= len(df.columns):
        raise IndexError(f"Answer Sheet column for subject {sub_i} is missing")
    y = df.iloc[2:, 2 * sub_i].dropna().astype(int).to_numpy()
    event_values = y - 1
    
    if len(event_values) != n_trials:
        raise ValueError(
            f"Subject {sub_i}: label count {len(event_values)} does not "
            f"match trial count {n_trials}"
        )


    events = np.column_stack((trial_starts,
                              np.zeros(n_trials, dtype=int),
                              event_values))

    # 10. Create EpochsArray.
    sub_epochs = mne.EpochsArray(data=data,
                                 info=info,
                                 tmin=times[0],
                                 events=events,
                                 event_id=event_id)

    return sub_epochs


def load_train_and_validation(folder_dir, sub_i, event_id, key='epo_train'):
    """
    Load training or validation data and create an MNE EpochsArray.

    Load a training or validation MAT file from the given directory,
    read channel names, positions, data, and event labels, and return
    an EpochsArray.

    Args:
        folder_dir (str or Path): Training or validation data directory.
        sub_i (int): One-based subject ID.
        event_id (dict): Mapping of event names to IDs.
        key (str): MAT key for epoch data. Defaults to 'epo_train'; use
            'epo_validation' for validation data.

    Returns:
        mne.EpochsArray: Converted training or validation epochs.
    """
    matfile_path = Path(folder_dir) / f"Data_Sample{sub_i:02d}.mat"

    mat_data = sio.loadmat(matfile_path)

    # 1. channel name and position
    epo = mat_data[key]
    mnt = mat_data['mnt']

    clab = [str(np.squeeze(label)) for label in mnt[0, 0]['clab'].squeeze()]
    pos3d = mnt[0, 0]['pos_3d']
    
    # MATLAB v7.3 / HDF5 may read (64, 3) as (3, 64).
    if pos3d.shape == (3, len(clab)):
        pos3d = pos3d.T
    
    if pos3d.shape != (len(clab), 3):
        raise ValueError(
            f"Unexpected pos3d shape: {pos3d.shape}; "
            f"expected ({len(clab)}, 3)"
        )
    # Check the original coordinate radii.
    original_radii = np.linalg.norm(pos3d, axis=1)
    
    print(
        "Original coordinate radii:",
        f"min={original_radii.min():.6f}, "
        f"median={np.median(original_radii):.6f}, "
        f"max={original_radii.max():.6f}"
    )
    
    # Target head-sphere radius in meters.
    target_radius = 0.095
    
    # Use one scale factor to preserve relative electrode geometry.
    source_radius = np.median(original_radii)
    scale = target_radius / source_radius
    
    pos3d_m = pos3d * scale

    # 2. fs
    fs = np.squeeze(epo[0, 0]['fs'])

    # 3. title
    title = str(np.squeeze(epo[0, 0]['title']))

    # 4. x (times, chs, trials)
    X = epo[0, 0]['x']

    # 5. y (event in one-hot encode, class_num*trials)
    y = epo[0, 0]['y']

    # 6. t (epoch time)
    t = epo[0, 0]['t']  # ms

    # 7. Convert to the format required by MNE.
    data = X / 1e6                              # uV → V
    data = np.transpose(data, (2, 1, 0))        # convert to trials*chs*times
    times = t.squeeze() / 1000.0                # ms → s

    # 8. Create info.
    info = mne.create_info(ch_names=clab, sfreq=fs, ch_types='eeg')
    info['description'] = title
    info['device_info'] = {'type': 'EEG', 'Model': 'BrainAmp'}

    # 9. Import montage coordinates.
    # a. Convert pos_3d to (n_ch, 3).
    pos3d = pos3d.T   # 64×3

    # b. Build ch_pos.
    ch_pos = {name: coord for name, coord in zip(clab, pos3d_m)}

    # c. Create DigMontage and attach it to info.
    montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame='head')

    # d. Set the montage after creating info.
    info.set_montage(montage)

    # 10. Build events.
    n_trials, _, n_times = data.shape
    trial_starts = np.arange(n_trials) * n_times
    event_values = np.argmax(y, axis=0)  # one-hot encoded to normal marker

    events = np.column_stack((trial_starts,
                              np.zeros(n_trials, dtype=int),
                              event_values))

    # 11. Create EpochsArray.
    sub_epochs = mne.EpochsArray(data=data,
                                 info=info,
                                 tmin=times[0],
                                 events=events,
                                 event_id=event_id)

    return sub_epochs


def add_split_metadata(epochs, subject, split):
    """
    Add metadata to distinguish train, valid, and test after merging.
    """
    epochs = epochs.copy()
    epochs.metadata = pd.DataFrame({
        "subject": [subject] * len(epochs),
        "split": [split] * len(epochs)
    })
    return epochs


def check_epochs_compatible(epochs_list):
    ref = epochs_list[0]

    for ep in epochs_list[1:]:
        if ep.ch_names != ref.ch_names:
            raise ValueError("Channel names differ; epochs cannot be merged")

        if ep.info["sfreq"] != ref.info["sfreq"]:
            raise ValueError("Sampling rates differ; epochs cannot be merged")

        if len(ep.times) != len(ref.times):
            raise ValueError("Epoch time-point counts differ; cannot merge")

        if not np.allclose(ep.times, ref.times):
            raise ValueError("Epoch time axes differ; epochs cannot be merged")

        if ep.event_id != ref.event_id:
            raise ValueError("Event IDs differ; epochs cannot be merged")


def merge_all_epochs(
    raw_data_dir=RAW_DATA_DIR,
    save_dir=SAVE_DIR,
    sub_i=1,
    event_id=EVENT_ID
):
    """
    Merge one subject's training, validation, and test epochs and save
    them as a FIF file.
    """
    raw_data_dir = Path(raw_data_dir)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_dir = raw_data_dir / "Training set"
    valid_dir = raw_data_dir / "Validation set"
    test_dir = raw_data_dir / "Test set"

    train_epochs = load_train_and_validation(
        train_dir,
        sub_i,
        event_id,
        key="epo_train"
    )

    valid_epochs = load_train_and_validation(
        valid_dir,
        sub_i,
        event_id,
        key="epo_validation"
    )

    test_epochs = load_test(
        test_dir,
        sub_i,
        event_id,
        key="epo_test"
    )

    train_epochs = add_split_metadata(train_epochs, sub_i, "train")
    valid_epochs = add_split_metadata(valid_epochs, sub_i, "valid")
    test_epochs = add_split_metadata(test_epochs, sub_i, "test")
    
    check_epochs_compatible([train_epochs, valid_epochs, test_epochs])


    merged_epochs = mne.concatenate_epochs(
        [train_epochs, valid_epochs, test_epochs],
        add_offset=True
    )

    save_path = save_dir / f"sub{sub_i:02d}-epo.fif"
    merged_epochs.save(save_path, overwrite=True)

    return merged_epochs


def raw_to_fif(raw_data_dir=RAW_DATA_DIR,
               event_id=EVENT_ID,
               save_dir=SAVE_DIR,):
    """
    Process all subjects in the raw data directories and save their
    epochs as FIF files.

    Load each subject's training, validation, and test data with
    load_train_and_validation or load_test, then save the results.

    Args:
        raw_data_dir (str or Path): Root directory of the raw data.
        event_id (dict): Mapping of event names to IDs.
        save_dir (str or Path): Directory for the output FIF files.

    Returns:
        None
    """

    raw_data_dir = Path(raw_data_dir)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("Starting processing for all subjects")
    
    for sub_i in SUB_LIST:
        
        print(f"Processing subject {sub_i:02d}")
        
        logname = save_dir / f'sub{sub_i:02d}-epo.txt'
        original_stdout = sys.stdout

        try:
            with open(logname, "w", encoding="utf-8") as output, redirect_stdout(output):

                merge_all_epochs(
                    raw_data_dir=raw_data_dir,
                    save_dir=save_dir,
                    sub_i=sub_i,
                    event_id=event_id
                )
    
        except Exception as e:
            sys.stdout = original_stdout
            print(f"Failed to process subject {sub_i:02d}")
            print(f"Error: {e}")
            continue
        
        finally:

            sys.stdout = original_stdout
        
        print(f"Saved subject {sub_i:02d}")
        
    print("Processing complete")

if __name__ == "__main__":
    raw_to_fif()
