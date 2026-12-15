# -*- coding: utf-8 -*-
"""
Created on Thu Sep 18 19:09:45 2025

Last modified 20261005
"""

import os
from pathlib import Path
import mne
import numpy as np
import scipy.io as sio
import logging
from collections import Counter
import sys
from contextlib import redirect_stdout
import gc

#%%
ROOT = Path('./')
SAVE_DIR = ROOT / 'data' /'1_epoch_data'
RAW_DATA_DIR = ROOT #/'data'/'0_raw_data'/'Data for offline Linguistic BCI'

SFREQ=256
T_MIN=-0.5 
T_MAX=2.5
NUM_SUBS=14
SUB_LIST=np.arange(1, NUM_SUBS+1) # Subject ID list.

SUB_NAME_LIST=['MM05', 'MM08', 'MM09', 'MM10', 'MM11', 'MM12', 'MM14', 'MM15',
               'MM16', 'MM18', 'MM19', 'MM20', 'MM21', 'P02']

EVENT_ID={'/iy/' :0, '/uw/' :1, '/m/' :2, '/n/' :3, '/piy/' :4, '/tiy/' :5, 
          '/diy/' :6, 'gnaw' :7, 'knew' :8, 'pat' :9, 'pot' :10,}

EOG_CHANNELS = ['VEO','HEO']
UNUSED_CHANNELS = ['M1', 'M2', 'EMG', 'EKG', 'Trigger']
EXCLUDE_CHANNELS = EOG_CHANNELS + UNUSED_CHANNELS

NEUROSCAN_TO_1020_MONTAGE_DICT = {'FP1' : 'Fp1',
                                  'FPZ' : 'Fpz',
                                  'FP2' : 'Fp2',
                                  'FZ'  : 'Fz',
                                  'FCZ' : 'FCz',
                                  'CZ'  : 'Cz',
                                  'CPZ' : 'CPz',
                                  'PZ'  : 'Pz',
                                  'POZ' : 'POz',
                                  'OZ'  : 'Oz',
                                  'CB1' : 'O9',
                                  'CB2' : 'O10'}
MONTAGE='standard_1020'

# Trials retained per class; typically 11 x 12 = 132 total.
# MM08 may have one fewer trial.
NUM_TRIALS_PER_CLASS = 12


#%%

def create_events_from_file(event_file_dir, sub_name, event_id):
    """Create an event array from the prompt and MATLAB files.
    
    Args:
        event_file_dir: Directory containing the event files.
        sub_name: Subject name used to construct filenames.
        event_id: Mapping from prompt text to event codes.
        
    Returns:
        NumPy array with [start sample, 0, event code] in each row.
    """
    # 1. Build and check file paths.
    event_file_dir=Path(event_file_dir)
    txtfile_path=event_file_dir/ (sub_name+'_p.txt')
    matfile_path=event_file_dir/ 'epoch_inds.mat'
    
    # Check whether the prompt text file exists.
    if not txtfile_path.is_file():
        raise FileNotFoundError(f"Prompt text file does not exist: {txtfile_path}")
        
    # Check whether the MATLAB file exists.
    if not matfile_path.is_file():
        raise FileNotFoundError(f"MATLAB data file does not exist: {matfile_path}")
    
    # 2. Read prompt labels and convert them to event codes.
    event_prompt_list=[]
    with open(file=txtfile_path, mode='r', encoding='utf-8') as file:
        event_prompt_list = file.read().splitlines()  # Strip line breaks.
        
    try:
        event_idx_list = [event_id[prompt] for prompt in event_prompt_list]
    except KeyError as e:
        raise KeyError(f"Prompt not found in event_id: '{e.args[0]}'") from e
    
    # 3. Read the starting sample index for each label.
    mat_data = sio.loadmat(matfile_path)
    thinking_inds=mat_data['thinking_inds'][0] # Imagined-task indices.
    assert len(thinking_inds)==len(event_idx_list), (
        f"Length mismatch: thinking_inds in epoch_inds.mat and "
        f"{sub_name}_p.txt have different lengths"
    )
    
    # 4. Build the event array.
    n_trials=len(event_idx_list)
    events=[]
    for event_i in range(n_trials):
        # MATLAB indices start at 1; Python indices start at 0.
        event_start=thinking_inds[event_i][0][0]-1
        event_code=event_idx_list[event_i]
        events.append([event_start, 0, event_code])
    events=np.array(events)
    
    return events


def create_raw_from_cnt(cnt_file_dir, event_id=EVENT_ID, 
                        mapping=NEUROSCAN_TO_1020_MONTAGE_DICT,
                        montage=MONTAGE, 
                        exclude_channels=EXCLUDE_CHANNELS):
    """Create an MNE Raw object from a Neuroscan .CNT file.
    
    Read a Neuroscan .CNT EEG file, rename channels, set electrode
    positions, select channels, and return the processed Raw object.
    
    Args:
        cnt_file_dir (str/Path): Directory containing the .CNT file.
        event_id (dict): Event ID mapping; defaults to EVENT_ID.
        mapping (dict): Channel name mapping; defaults to
            NEUROSCAN_TO_1020_MONTAGE_DICT.
        montage (str/dict): Electrode montage; defaults to MONTAGE.
        exclude_channels (list): Channels to exclude; defaults to
            EXCLUDE_CHANNELS.
    
    Returns:
        mne.io.Raw: Processed Raw object.
    
    Raises:
        FileNotFoundError: The specified directory does not exist.
        AssertionError: The directory does not contain exactly one CNT.
    """
    # Convert the input to Path for consistent path handling.
    cnt_file_dir = Path(cnt_file_dir)
    
    # Check that the directory exists.
    if not cnt_file_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {cnt_file_dir}")
    
    # Find and deduplicate .CNT files regardless of case.
    cnt_files = list(set(cnt_file_dir.glob("*.CNT")) | set(cnt_file_dir.glob("*.cnt")))
    
    # Require exactly one .CNT file.
    assert len(cnt_files)==1, f"Expected one CNT EEG file; found {len(cnt_files)} files"
    
    # Read the .CNT file with MNE.
    raw = mne.io.read_raw_cnt(input_fname=cnt_files[0], 
                            data_format='auto',  # Detect data format.
                            preload=True,       # Load data into memory.
                            verbose=None)       # Suppress verbose logs.
    
    # Rename channels using the mapping.
    raw.rename_channels(mapping=mapping)
    
    # Get standard electrode positions.
    montage = mne.channels.make_standard_montage(montage)
    
    # Set the electrode montage.
    raw.set_montage(montage=montage,
                   match_case=True,     # Match case.
                   match_alias=False,   # Disable alias matching.
                   on_missing='warn')   # Warn on missing electrodes.
    
    # Keep EEG channels and exclude the specified channels.
    raw.pick(picks='eeg',              # Keep EEG channels.
            exclude=exclude_channels)  # Exclude specified channels.
    
    # Return the processed Raw object.
    return raw


def raw_to_epoch_list(
    raw,
    events,
    event_id=EVENT_ID,
    num_trials_per_class=NUM_TRIALS_PER_CLASS,
    tmin=T_MIN,
    tmax=T_MAX
):
    """
    Split continuous EEG into a list of Epochs by event type.

    Keep the requested number of trials per event type. If a subject
    has one fewer trial, use all available trials for that type.
    
    Args:
        raw (mne.io.Raw):
            Preprocessed continuous EEG data.

        events (np.ndarray):
            Event array with shape (n_events, 3).

        event_id (dict):
            Event ID mapping.

        num_trials_per_class (int):
            Number of trials to retain per class.

        tmin (float):
            Epoch start time in seconds.

        tmax (float):
            Epoch end time in seconds.

    Returns:
        epoch_list:
            List of Epochs objects, one per event type.
    """

    # Create the Epochs object.
    epochs = mne.Epochs(
        raw=raw,
        events=events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        picks="eeg",
        preload=True,
        on_missing="warn"
    )

    epoch_list = []

    for event_key, event_val in event_id.items():

        # Select all epochs for the current event type.
        epochs_select = epochs[event_key]

        total_trials = len(epochs_select)
        required_trials = num_trials_per_class

        # Check that enough trials are available.
        if total_trials < required_trials - 1:
            raise ValueError(
                f"Insufficient trials for {event_key}: "
                f"required {required_trials}, found {total_trials} trials"
            )

        # Allow exactly one fewer trial as a special case.
        if total_trials == required_trials - 1:
            required_trials = total_trials

        # Keep the last required_trials trials.
        epochs_class = epochs_select[-required_trials:]

        print(
            f"[{event_key}] total trials: {total_trials} | "
            f"retained: {len(epochs_class)}"
        )

        epoch_list.append(epochs_class)

    return epoch_list


def merge_epoch_list_to_one(epoch_list, sfreq=SFREQ, resample = True):
    """Concatenate Epochs objects and resample to a common format.
    
    This EEG helper:
    1. Concatenates Epochs from multiple tasks or conditions.
    2. Resamples the combined data to a common frequency.
    3. Reports trial counts.


    Args:
        epoch_list (list of mne.Epochs): Epochs to concatenate,
            typically from bdf_to_epoch_list.
        sfreq (float): Target sampling frequency in Hz.
        resample (bool): Whether to resample.
                       
    Returns:
        mne.Epochs: Combined and optionally resampled data with
            concatenated samples, updated events, and common timing.
    
    Raises:
        ValueError: Input list is empty, sfreq is nonpositive, or
            target frequency exceeds the original frequency.
        RuntimeError: Concatenation or resampling fails.

    Examples:
        >>> # Assume epoch_list_train comes from bdf_to_epoch_list.
        >>> merged_epochs = merge_epoch_list_to_one(epoch_list_train, 250)
    """
    # Validate parameters.
    if not epoch_list:
        raise ValueError("epoch_list cannot be empty")
    if sfreq <= 0:
        raise ValueError("Sampling frequency must be positive")
    
    # Check that the target sampling frequency is valid.
    original_sfreq = epoch_list[0].info['sfreq']
    if sfreq > original_sfreq:
        raise ValueError(
            f"Target frequency ({sfreq} Hz) cannot exceed "
            f"original frequency ({original_sfreq} Hz)")
    
    # Concatenate data.
    try:
        # Concatenate Epochs with MNE.
        merged_epochs = mne.concatenate_epochs(epoch_list)
        
        if resample:
            # Resample with the antialiasing polyphase method.
            merged_epochs.resample(
                sfreq = sfreq,
                npad = 'auto',  # Pad automatically at boundaries.
                window = 'auto',
                pad = 'edge',  # Pad edges to reduce artifacts.
                method = 'polyphase',  # Preserve signal features.
                verbose = None)
        
        # Count trials.
        events = merged_epochs.events
        event_counts = Counter(events[:, 2])
        
        print("\nStatistics after concatenation:")
        for event_name, count in sorted(event_counts.items()):
            print(f"Event {event_name} has {count} trials")
        
        return merged_epochs
        
    except Exception as e:
        raise RuntimeError(f"Concatenation/resampling failed: {str(e)}") from e

#%% Convert raw data to FIF files

def raw_to_fif(
    raw_data_dir=RAW_DATA_DIR,
    event_id=EVENT_ID,
    save_dir=SAVE_DIR
):
    """
    Convert Kara One CNT data to MNE Epochs and save FIF files.

    Workflow:
    1. Iterate through all subject data directories.
    2. Read prompts and epoch_inds.mat to build MNE events per subject.
    3. Read the subject's Neuroscan CNT file as an MNE Raw object.
    4. Split continuous Raw data into Epochs by event class.
    5. Retain the requested number of trials per class.
    6. Concatenate all classes into one Epochs object.
    7. Resample to the requested sampling frequency.
    8. Save the result as a FIF file.
    9. Write a separate processing log for each subject.
    10. Release large objects after each subject to limit memory use.

    Parameters
    ----------
    raw_data_dir : str or pathlib.Path
        Root directory containing subject folders such as
        MM05, MM08, MM09, ..., P02.

    event_id : dict
        Mapping from event labels to event codes. For example:
        {
            '/iy/': 1,
            '/uw/': 2,
            ...
        }

    save_dir : str or pathlib.Path
        Output directory for each subject's processed Epochs file.
        Filenames follow this pattern:
        sub01-epo.fif, sub02-epo.fif, ...

    Returns
    -------
    None
        Results are saved to disk; no object is returned.

    Raises
    ------
    FileNotFoundError
        Raised when raw_data_dir does not exist.

    ValueError
        Raised when event_id is empty.

    Notes
    -----
    Standard output is redirected to a per-subject text log, such as:

        sub01_epo.txt

    For compatibility with IDEs such as Spyder, try/except/finally
    restores sys.stdout to original_stdout.

    The following large objects are deleted after each subject:

        raw
        events
        sub_epoch_list
        sub_epochs

    gc.collect() then helps limit memory use across subjects.
    """

    # 1. Initialize paths.
    # Convert inputs to Path for portable path construction.
    raw_data_dir = Path(raw_data_dir)
    save_dir = Path(save_dir)

    # Create the output directory and its parents if needed.
    save_dir.mkdir(parents=True, exist_ok=True)

    # Check that the raw data directory exists.
    if not raw_data_dir.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_data_dir}")

    # Check that the event mapping is not empty.
    if not event_id:
        raise ValueError("event_id cannot be empty")

    print("Starting processing for all subjects")

    # 2. Process subjects one at a time.
    for sub_i in SUB_LIST:

        print(f"Processing subject {sub_i:02d}")

        # Initialize large objects so finally can release them safely.
        raw = None
        events = None
        sub_epoch_list = None
        sub_epochs = None

        # Map subject number to name, e.g., 1 maps to MM05.
        sub_name = SUB_NAME_LIST[sub_i - 1]

        # Current subject's data folder.
        cnt_file_folder = raw_data_dir / sub_name

        # Current subject's log path.
        logname = save_dir / f"sub{sub_i:02d}-epo.txt"

        # Save current stdout; IDEs may wrap it, so restore this object.
        original_stdout = sys.stdout

        try:
            # 3. Redirect this subject's processing log.
            # redirect_stdout restores stdout; finally repeats this.
            with open(logname, "w", encoding="utf-8") as output, redirect_stdout(output):

                print(f"Subject: {sub_name}")
                print(f"Data folder: {cnt_file_folder}")

                # 4. Create events from prompts and epoch_inds.mat.
                # events shape = (n_events, 3)
                # Each row contains:
                # [event_start_sample, 0, event_code]
                events = create_events_from_file(
                    event_file_dir=cnt_file_folder,
                    sub_name=sub_name,
                    event_id=event_id
                )

                # 5. Read the CNT file and create a Raw object.
                # create_raw_from_cnt reads CNT, renames channels,
                # sets the standard_1020 montage, and excludes non-EEG
                # channels such as EOG, EMG, EKG, and Trigger.
                raw = create_raw_from_cnt(
                    cnt_file_dir=cnt_file_folder,
                    event_id=event_id,
                    mapping=NEUROSCAN_TO_1020_MONTAGE_DICT,
                    montage=MONTAGE,
                    exclude_channels=EXCLUDE_CHANNELS
                )

                # 6. Split Raw into Epochs by class.
                # Each list element contains one class, with at most
                # NUM_TRIALS_PER_CLASS trials.
                sub_epoch_list = raw_to_epoch_list(
                    raw,
                    events,
                    event_id=event_id,
                    num_trials_per_class=NUM_TRIALS_PER_CLASS,
                    tmin=T_MIN,
                    tmax=T_MAX
                )

                # 7. Concatenate class Epochs and resample to SFREQ.
                sub_epochs = merge_epoch_list_to_one(
                    epoch_list=sub_epoch_list,
                    sfreq=SFREQ
                )

                # 8. Save the FIF file with MNE's usual -epo.fif suffix.
                save_path = save_dir / f"sub{sub_i:02d}-epo.fif"

                sub_epochs.save(
                    save_path,
                    overwrite=True
                )

                print(f"Saved to: {save_path}")

        except Exception as e:
            # 9. Report this subject's failure to the console.
            sys.stdout = original_stdout

            print(f"Subject {sub_i:02d} ({sub_name}) failed")
            print(f"Error: {e}")

            # Continue with the next subject.
            continue

        finally:
            # 10. Restore stdout for IDE compatibility.
            sys.stdout = original_stdout

            # 11. Release large objects, especially raw and sub_epochs.
            if raw is not None:
                del raw

            if events is not None:
                del events

            if sub_epoch_list is not None:
                del sub_epoch_list

            if sub_epochs is not None:
                del sub_epochs

            # 12. Collect objects that no longer have references.
            gc.collect()

        # Reaching this point means the subject completed successfully.
        print(f"Saved: subject {sub_i:02d} ({sub_name})")

    print("All processing is complete")


if __name__ == "__main__":
    raw_to_fif()


