# -*- coding: utf-8 -*-
"""
Created on Sat Jun 14 21:34:35 2025

Processing principles
---------------------
1. Keep the workflow: raw data to Epochs, CAR, optional ICA,
   frequency processing, and time cropping.
2. Filter the full Epoch before cropping the time window.
3. Keep intermediate Epochs, including CAR and ICA outputs and
   full-band data, in memory only.
4. Filtering and cropping functions only return Epochs. This script
   saves the final clean FIF for each time-window and frequency band.
5. Skip ICA when prob_critera_ic is None. For a value from 0 to 1,
   run ICA and ICLabel.
6. When ICA runs, retain its model, ICLabel CSV, excluded-component
   records, and optional quality-control plots.
   
Last modified 20261005
"""

# %% 1. Set the working directory
from pathlib import Path

current_path = Path.cwd()
print("Current directory:", current_path)

# %% 2. Import packages
import gc
from contextlib import redirect_stdout

import mne
import numpy as np
import pandas as pd

from utility.IBCIC2020Track3 import raw_to_fif
from utility.preprocess import (
    get_excluded_ics,
    plot_waveform_spectrum,
    sub_frequency_split,
    sub_ica_apply,
    sub_ica_train,
    sub_time_split,
)
from config.IBCIC2020Track3_config import Config

# %% 3. Set preprocessing parameters
CONFIG = Config()

random_state = CONFIG.random_state
sub_list = CONFIG.sub_list
BG_name_list = CONFIG.BG_name_list
BG_list = CONFIG.BG_list
timewin_name_list = CONFIG.timewin_name_list
timewin_list = CONFIG.timewin_list
NF_freq_list = CONFIG.NF_freq_list
event_id = CONFIG.event_id
prob_critera_ic = CONFIG.prob_critera_ic
artifact_type = CONFIG.artifact_type

n_jobs = 8
np.random.seed(random_state)

# Quality-control options may use disk space but save no intermediate
# Epoch FIF files.
PLOT_ICA_PROPERTIES = False
PLOT_ICA_COMPARISON = False
PLOT_FINAL_DATA = False

data_dir = Path("./data")
path_list = ['0_raw_data','1_epoch_data','2_preprocessed',]
for path in path_list:
    folder_path=data_dir / path
    folder_path.mkdir(parents=True, exist_ok=True)

# %% 4. Convert data and create Epochs
raw_data_dir = data_dir/'0_raw_data'/'Track#3 Imagined speech classification'
epoch_data_dir = data_dir/'1_epoch_data'

raw_to_fif(
    raw_data_dir=raw_data_dir,
    event_id=event_id,
    save_dir=epoch_data_dir,
)

# %% 5. Per subject: CAR -> optional ICA -> filtering -> cropping
# Release each subject's data before processing the next subject.
for sub_i in sub_list:
    subject_name = f"sub{sub_i:02d}"
    print(f"\n{'=' * 20} Processing {subject_name} {'=' * 20}")

    subject_final_dir = data_dir/ '2_preprocessed' / subject_name
    subject_ica_dir = subject_final_dir / 'ICA'
    subject_ica_dir.mkdir(parents=True, exist_ok=True)

    # %% 5.1 Load Epochs and apply CAR in memory; save no CAR FIF
    source_fif = epoch_data_dir / f"{subject_name}-epo.fif"
    sub_epochs_CAR = mne.read_epochs(
        source_fif,
        preload=True,
        verbose=False,
    )
    
    sub_epochs_CAR.set_eeg_reference(ref_channels="average")

    # %% 5.2 Decide whether to run ICA using prob_critera_ic
    # None: Skip ICA and use the CAR data as clean data.
    # Value from 0 to 1: Train ICA, run ICLabel, and exclude target
    # artifact components using the probability threshold.
    if prob_critera_ic is None:
        print(
            f"{subject_name}: prob_critera_ic=None; skipping ICA. "
            "Using CAR data directly as clean data."
        )
        sub_epochs_clean = sub_epochs_CAR

    else:
        if isinstance(prob_critera_ic, (bool, np.bool_)):
            raise TypeError(
                "prob_critera_ic must be None or a number from 0 to 1, "
                "not a bool."
            )

        try:
            prob_thresh = float(prob_critera_ic)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "prob_critera_ic must be None or a number from 0 to 1."
            ) from exc

        if not 0.0 <= prob_thresh <= 1.0:
            raise ValueError(
                "prob_critera_ic must lie within [0, 1]; "
                f"received {prob_thresh}."
            )

        # Prefiltering for ICA training occurs only on an internal copy.
        # The input already has CAR, so need_CAR=False.
        # ICA rank remains n_ch-1 after CAR.
        sub_ica = sub_ica_train(
            epochs=sub_epochs_CAR,
            fname=subject_name,
            NF_freq_list=NF_freq_list,
            out_dir=subject_ica_dir,
            random_state=random_state,
            n_jobs=n_jobs,
            need_CAR=False,
            assume_car_rank=True,
            plot_ic=PLOT_ICA_PROPERTIES,
        )

        # Keep the ICLabel CSV, ICA model, and plots in the ICA folder.
        ica_df = pd.read_csv(
            subject_ica_dir / f"{subject_name}_iclabels.csv"
        )
        exclude_idx_list, exclude_label_list = get_excluded_ics(
            df=ica_df,
            artifact_type=artifact_type,
            prob_thresh=prob_thresh,
        )

        # Save no intermediate raw, raw_ic, or clean Epoch FIF files.
        # Keep clean Epochs in memory for final filtering and cropping.
        sub_epochs_clean = sub_ica_apply(
            epochs=sub_epochs_CAR,
            ica=sub_ica,
            fname=subject_name,
            exclude_label_list=exclude_label_list,
            exclude_idx_list=exclude_idx_list,
            output_dir=subject_ica_dir,
            save_ica=True,
            plot_comparison=PLOT_ICA_COMPARISON,
            n_jobs=n_jobs,
        )

        del (
            sub_ica,
            ica_df,
            exclude_idx_list,
            exclude_label_list,
        )
        gc.collect()

    # %% 5.3 Filter full Epochs, crop, and save final FIF files
    fname = f"{subject_name}_clean"
    logname = subject_final_dir / f"{fname}_filter_then_crop.txt"

    with open(logname, "w", encoding="utf-8") as log_file:
        with redirect_stdout(log_file):
            print("Data type: clean")
            print(
                f"Epoch range: {sub_epochs_clean.tmin} "
                f"to {sub_epochs_clean.tmax} seconds"
            )
            print(f"Sampling rate: {sub_epochs_clean.info['sfreq']} Hz")

            # 1. Generate each frequency band from full clean Epochs.
            for BG_name, sub_epochs_BG in sub_frequency_split(
                epochs=sub_epochs_clean,
                NF_freq_list=NF_freq_list,
                BG_list=BG_list,
                BG_name_list=BG_name_list,
                n_jobs=n_jobs,
            ):
                try:
                    # 2. Crop each time window after filtering this band.
                    for timewin_name, sub_epochs_final in sub_time_split(
                        epochs=sub_epochs_BG,
                        timewin_list=timewin_list,
                        timewin_name_list=timewin_name_list,
                    ):
                        try:
                            # 3. Name and save final files in this script.
                            final_name = (
                                f"{fname}_{timewin_name}_{BG_name}-epo.fif"
                            )
                            final_path = subject_final_dir / final_name

                            print(f"Saving final file: {final_path}")
                            sub_epochs_final.save(final_path, overwrite=True,)

                            # 4. Optionally plot the final data.
                            if PLOT_FINAL_DATA:
                                plot_waveform_spectrum(
                                    epochs=sub_epochs_final,
                                    output_dir=subject_final_dir,
                                    title=f"{fname}_{timewin_name}_{BG_name}",
                                    n_jobs=n_jobs,
                                )

                        finally:
                            del sub_epochs_final
                            gc.collect()

                finally:
                    del sub_epochs_BG
                    gc.collect()

    # When ICA is skipped, both names refer to the same Epoch object.
    # Delete both names; the object is freed when no references remain.
    del sub_epochs_clean, sub_epochs_CAR
    gc.collect()
