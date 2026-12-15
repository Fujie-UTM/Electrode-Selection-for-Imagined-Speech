# -*- coding: utf-8 -*-
"""BCIC EEG preprocessing utilities for clean FIF output only.

Processing design
-----------------
1. ICA-related files and QC figures may be saved.
2. Intermediate Epoch FIF files are not saved.
3. Frequency filtering and time cropping return Epoch objects to the caller.
4. Only sensor-space clean EEG data are retained in the final workflow.

Last modified 20261005
"""

import gc
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA
from mne_icalabel import label_components


CONFIG = {
    "notch_iir_params": dict(order=4, ftype="butter"),
    "BP_iir_params": dict(order=4, ftype="butter"),
    "wave_plot_n_chs": 10,
    "wave_plot_n_epochs": 10,
    "wave_plot_scalings": 400e-6,
}


def apply_iir_notch_filters(epochs, freqs, picks, n_jobs=1):
    """Apply IIR notch filters to full-length epochs, one frequency at a time.

    Load the epoch data and apply an IIR notch filter at each specified
    frequency. The input ``epochs`` object is modified in place.

    Args:
        epochs: Epoch object to filter.
        freqs: Notch frequencies in Hz. If ``None`` or empty, no filtering
            is performed.
        picks: Channel indices or selection to filter.
        n_jobs: Number of parallel jobs used for filtering. Defaults to 1.

    Returns:
        The modified Epoch object. If ``freqs`` is ``None`` or empty,
        the original object is returned unchanged.

    Notes:
        Frequencies outside ``(0, Nyquist)`` are skipped with a message.
    """
    if freqs is None or len(freqs) == 0:
        return epochs

    epochs.load_data()
    sfreq = float(epochs.info["sfreq"])
    nyquist = sfreq / 2.0
    data = epochs.get_data(copy=False)

    for freq in freqs:
        freq = float(freq)

        if not 0 < freq < nyquist:
            print(
                f"Skipping invalid notch frequency {freq:g} Hz; "
                f"the current Nyquist frequency is {nyquist:g} Hz."
            )
            continue

        data[:, picks, :] = mne.filter.notch_filter(
            x=data[:, picks, :],
            Fs=sfreq,
            freqs=[freq],
            trans_bandwidth=2,
            method="iir",
            phase="zero",
            iir_params=CONFIG["notch_iir_params"],
            n_jobs=n_jobs,
        )

    return epochs


def plot_waveform_spectrum(
    epochs,
    output_dir,
    title="postprocess",
    n_jobs=1,
):
    """Plot and save EEG epoch waveforms and power spectra.

    Select all EEG channels, plot time-domain waveforms with the
    Matplotlib backend, and compute and plot Welch power spectral
    density. Save the resulting figures as PNG files.

    Args:
        epochs: MNE Epoch object containing EEG data.
        output_dir: Figure output directory. It and its parents are
            created if needed.
        title: Figure title and output filename prefix. Defaults to
            ``"postprocess"``.
        n_jobs: Number of parallel jobs used for PSD computation.
            Defaults to 1.

    Raises:
        ValueError: If the input epochs have no EEG channels.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    picks = mne.pick_types(
        epochs.info,
        eeg=True,
        exclude=[],
    )

    if len(picks) == 0:
        raise ValueError(
            "No EEG channels found in the input epochs. "
            f"Current channel types: {epochs.get_channel_types(unique=True)}"
        )

    with mne.viz.use_browser_backend("matplotlib"):
        fig_wave = epochs.plot(
            picks=picks,
            n_channels=min(CONFIG["wave_plot_n_chs"], len(picks)),
            n_epochs=min(CONFIG["wave_plot_n_epochs"], len(epochs)),
            title=title,
            events=False,
            scalings={"eeg": CONFIG["wave_plot_scalings"]},
            show=False,
        )
        fig_wave.savefig(
            output_dir / f"{title}_waveform.png",
            bbox_inches="tight",
        )
        plt.close(fig_wave)

        psd = epochs.compute_psd(
            method="welch",
            picks=picks,
            n_jobs=n_jobs,
        )
        fig_spec = psd.plot(
            picks="all",
            amplitude=False,
            xscale="log",
            show=False,
        )
        fig_spec.savefig(
            output_dir / f"{title}_spectrum.png",
            bbox_inches="tight",
        )
        plt.close(fig_spec)

    plt.close("all")
    gc.collect()


def ica_preparation_epoch(
    epochs,
    NF_freq_list,
    n_jobs,
    need_CAR=True,
):
    """Create a prefiltered epoch copy for ICA and ICLabel.

    Copy and load the input epochs, optionally apply common average
    reference (CAR), then apply IIR notch and 1-100 Hz band-pass filters
    to all EEG channels. The upper cutoff is capped at Nyquist minus
    0.01 Hz.

    Args:
        epochs: MNE Epoch object to process.
        NF_freq_list: IIR notch frequencies in Hz.
        n_jobs: Number of parallel jobs for notch and band-pass filtering.
        need_CAR: Whether to apply CAR to EEG channels. Defaults to True.

    Returns:
        Epoch copy after optional CAR, notch filtering, and 1-100 Hz
        prefiltering.

    Raises:
        ValueError: If fewer than two EEG channels are available.
        ValueError: If the sampling rate is too low for a 1 Hz high-pass
            prefilter.
    """
    epochs_prepared = epochs.copy().load_data()

    if need_CAR:
        epochs_prepared.set_eeg_reference(ref_channels="average")

    picks = mne.pick_types(
        epochs_prepared.info,
        eeg=True,
        exclude=[],
    )

    if len(picks) < 2:
        raise ValueError(
            f"Too few EEG channels to prepare ICA data: n_ch={len(picks)}"
        )

    apply_iir_notch_filters(
        epochs=epochs_prepared,
        freqs=NF_freq_list,
        picks=picks,
        n_jobs=n_jobs,
    )

    sfreq = float(epochs_prepared.info["sfreq"])
    h_freq = min(100.0, sfreq / 2.0 - 0.01)

    if h_freq <= 1.0:
        raise ValueError(
            "Sampling rate is too low for the ICA 1 Hz high-pass "
            f"prefilter: sfreq={sfreq}"
        )

    epochs_prepared.filter(
        l_freq=1.0,
        h_freq=h_freq,
        method="iir",
        iir_params=CONFIG["BP_iir_params"],
        phase="zero",
        picks=picks,
        n_jobs=n_jobs,
    )

    return epochs_prepared


def sub_ica_train(
    epochs,
    fname,
    NF_freq_list,
    out_dir,
    random_state=None,
    n_jobs=1,
    need_CAR=True,
    assume_car_rank=None,
    plot_ic=True,
):
    """Fit ICA, classify components with ICLabel, and save the results.

    Prepare an epoch copy for ICA and ICLabel. Set the number of
    components based on the EEG channel count and the rank constraint
    from CAR, then fit ICA with extended Infomax. Classify the fitted
    components with ICLabel and save labels, probabilities, and the ICA
    model. Component property figures can also be saved.

    Args:
        epochs: MNE Epoch object used to fit ICA.
        fname: Prefix for output filenames.
        NF_freq_list: IIR notch frequencies in Hz.
        out_dir: Output directory for the ICA model, labels, and figures.
            It is created if needed.
        random_state: Random state for reproducible ICA initialization.
            Defaults to None.
        n_jobs: Number of parallel jobs for preprocessing. Defaults to 1.
        need_CAR: Whether to apply CAR before ICA. Defaults to True.
        assume_car_rank: Whether to assume CAR reduces EEG rank by one.
            If None, this matches ``need_CAR``. Defaults to None.
        plot_ic: Whether to save each component's property figures.
            Defaults to True.

    Returns:
        Fitted and saved MNE ICA object.

    Raises:
        ValueError: If fewer than two EEG channels are available.
        ValueError: If component names, ICLabel labels, and predicted
            probabilities have different counts.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs_prepared = ica_preparation_epoch(
        epochs=epochs,
        NF_freq_list=NF_freq_list,
        n_jobs=n_jobs,
        need_CAR=need_CAR,
    )

    picks_eeg = mne.pick_types(
        epochs_prepared.info,
        eeg=True,
        exclude="bads",
    )
    n_ch = len(picks_eeg)

    if n_ch < 2:
        raise ValueError(f"Too few EEG channels to fit ICA: n_ch={n_ch}")

    if assume_car_rank is None:
        assume_car_rank = need_CAR

    n_components = n_ch - 1 if assume_car_rank else n_ch

    ica = ICA(
        n_components=n_components,
        method="infomax",
        fit_params=dict(extended=True),
        max_iter=2000,
        random_state=random_state,
    )
    ica.fit(
        epochs_prepared,
        picks=picks_eeg,
    )

    ic_label_dict = label_components(
        epochs_prepared,
        ica,
        method="iclabel",
    )
    labels = ic_label_dict["labels"]
    proba = ic_label_dict["y_pred_proba"]
    ic_names = [f"ICA{idx:03d}" for idx in range(ica.n_components_)]

    if not (len(ic_names) == len(labels) == len(proba)):
        raise ValueError(
            "IC counts do not match: "
            f"n_components={len(ic_names)}, "
            f"len(labels)={len(labels)}, "
            f"len(proba)={len(proba)}"
        )

    pd.DataFrame(
        {
            "IC_index": np.arange(len(ic_names), dtype=int),
            "IC_name": ic_names,
            "Type": labels,
            "Proba": proba,
        }
    ).to_csv(
        out_dir / f"{fname}_iclabels.csv",
        index=False,
        encoding="utf-8-sig",
    )

    ica.save(
        out_dir / f"{fname}-ica.fif",
        overwrite=True,
    )

    if plot_ic:
        fig_dir = out_dir / f"{fname}_IC_properties"
        fig_dir.mkdir(parents=True, exist_ok=True)

        for ic_idx, ic_name in enumerate(ic_names):
            figures = ica.plot_properties(
                epochs_prepared,
                picks=ic_idx,
                show=False,
            )

            for fig_idx, fig in enumerate(figures):
                fig.savefig(
                    fig_dir / f"{fname}_{ic_name}_property-{fig_idx}.png",
                    bbox_inches="tight",
                    dpi=150,
                )
                plt.close(fig)

    del epochs_prepared
    gc.collect()
    return ica


def get_excluded_ics(df, artifact_type, prob_thresh):
    """Select components to reject by ICLabel class and probability.

    Args:
        df: ICLabel results with ``IC_name``, ``Type``, and ``Proba``
            columns.
        artifact_type: Artifact classes to reject.
        prob_thresh: Minimum ICLabel classification probability.

    Returns:
        A pair of lists: indices of components to reject and their
        ICLabel class labels.

    Raises:
        ValueError: If ``IC_name``, ``Type``, or ``Proba`` is missing.
    """
    required_columns = {"IC_name", "Type", "Proba"}
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            "ICLabel table is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    filtered_df = df[
        (df["Proba"] >= prob_thresh)
        & (df["Type"].isin(artifact_type))
    ]

    exclude_idx_list = [
        int(ic_name.removeprefix("ICA"))
        for ic_name in filtered_df["IC_name"]
    ]
    exclude_label_list = filtered_df["Type"].astype(str).tolist()

    return exclude_idx_list, exclude_label_list


def sub_ica_apply(
    epochs,
    ica,
    fname,
    exclude_label_list,
    exclude_idx_list,
    output_dir=None,
    save_ica=False,
    plot_comparison=False,
    n_jobs=1,
):
    """Remove specified ICA components and return clean sensor epochs.

    Normalize, deduplicate, and validate the component indices and
    labels. Copy the ICA and Epoch objects, then remove the specified
    components from the epoch data. Optionally save rejection details,
    the updated ICA model, and waveform and PSD figures for clean data.

    Args:
        epochs: MNE Epoch object to clean.
        ica: Fitted MNE ICA object.
        fname: Prefix for output filenames.
        exclude_label_list: Labels for components to reject. If None,
            each rejected component is labeled ``"unknown"``.
        exclude_idx_list: Component indices to reject, as one integer,
            a sequence of integers, or None. None rejects nothing.
        output_dir: Output directory. If None, no rejection details,
            ICA model, or comparison figures are saved.
        save_ica: Whether to save the ICA model with exclusions set.
            Requires ``output_dir``. Defaults to False.
        plot_comparison: Whether to save waveform and PSD figures for
            clean epochs. Requires ``output_dir``. Defaults to False.
        n_jobs: Number of parallel jobs for PSD plots. Defaults to 1.

    Returns:
        MNE Epoch copy in sensor space after component removal. The
        input ``epochs`` object is not modified in place.

    Raises:
        ValueError: If the ICA object has not been fitted.
        ValueError: If the index and label lists have different lengths.
        ValueError: If a component index is outside the valid ICA range.
    """
    if not hasattr(ica, "n_components_") or ica.n_components_ is None:
        raise ValueError("The input ICA object has not been fitted")

    all_idx = set(range(ica.n_components_))

    if exclude_idx_list is None:
        exclude_idx_list = []
    elif isinstance(exclude_idx_list, (int, np.integer)):
        exclude_idx_list = [int(exclude_idx_list)]
    else:
        exclude_idx_list = [int(idx) for idx in exclude_idx_list]

    if exclude_label_list is None:
        exclude_label_list = ["unknown"] * len(exclude_idx_list)
    else:
        exclude_label_list = [str(label) for label in exclude_label_list]

    if len(exclude_idx_list) != len(exclude_label_list):
        raise ValueError(
            "exclude_idx_list and exclude_label_list lengths differ: "
            f"{len(exclude_idx_list)} != {len(exclude_label_list)}"
        )

    unique_pairs = []
    seen_idx = set()
    for idx, label in zip(exclude_idx_list, exclude_label_list):
        if idx not in seen_idx:
            unique_pairs.append((idx, label))
            seen_idx.add(idx)

    exclude_idx_list = [idx for idx, _ in unique_pairs]
    exclude_label_list = [label for _, label in unique_pairs]

    invalid_idx = [idx for idx in exclude_idx_list if idx not in all_idx]
    if invalid_idx:
        raise ValueError(
            f"Invalid IC indices: {invalid_idx}; "
            f"valid range is 0 to {ica.n_components_ - 1}."
        )

    output_path = None if output_dir is None else Path(output_dir)
    if output_path is not None:
        output_path.mkdir(parents=True, exist_ok=True)
        info_lines = ["Rejected ICs", "index\tlabel"]
        info_lines.extend(
            [f"{idx}\t{label}" for idx, label in unique_pairs]
            or ["None\tNone"]
        )
        (output_path / f"{fname}_rejected-ICs.txt").write_text(
            "\n".join(info_lines),
            encoding="utf-8",
        )

    ica_clean = ica.copy()
    ica_clean.exclude = sorted(exclude_idx_list)
    epochs_clean = epochs.copy().load_data()

    if exclude_idx_list:
        n_pca_components = max(len(ica.ch_names) - 1, 1)
        ica_clean.apply(
            epochs_clean,
            n_pca_components=n_pca_components,
        )

    if output_path is not None and save_ica:
        ica_clean.save(
            output_path / f"{fname}_clean-ica.fif",
            overwrite=True,
        )

    if output_path is not None and plot_comparison:
        plot_waveform_spectrum(
            epochs=epochs_clean,
            output_dir=output_path,
            title=f"{fname}_clean",
            n_jobs=n_jobs,
        )

    return epochs_clean


def sub_time_split(
    epochs,
    timewin_list,
    timewin_name_list,
):
    """Crop epochs to each time window and yield its name and result.

    Validate each window name and time range against the input epochs,
    then copy and crop the epochs. Each iteration yields a window name
    and its cropped epochs. No files are saved.

    Args:
        epochs: MNE Epoch object to crop.
        timewin_list: Time windows, each a two-element ``(tmin, tmax)``
            sequence in seconds.
        timewin_name_list: Names corresponding to ``timewin_list``.
            Each name must be a nonempty string.

    Yields:
        A ``(timewin_name, epochs_t)`` pair containing the window name
        and cropped epochs.

    Raises:
        ValueError: If the window and name lists have different lengths.
        ValueError: If ``timewin_list`` is empty.
        ValueError: If a window name is not a nonempty string.
        ValueError: If a window does not have exactly two bounds.
        ValueError: If a window starts at or after its end.
        ValueError: If a window exceeds the input epoch time range.
    """
    if len(timewin_list) != len(timewin_name_list):
        raise ValueError(
            "timewin_list and timewin_name_list lengths differ: "
            f"{len(timewin_list)} != {len(timewin_name_list)}"
        )

    if len(timewin_list) == 0:
        raise ValueError("timewin_list cannot be empty")

    sfreq = float(epochs.info["sfreq"])
    tolerance = 0.5 / sfreq
    epochs_tmin = float(epochs.tmin)
    epochs_tmax = float(epochs.tmax)

    for timewin_name, timewin in zip(timewin_name_list, timewin_list):
        if not isinstance(timewin_name, str) or not timewin_name.strip():
            raise ValueError(
                f"Time window name must be a nonempty string; "
                f"got {timewin_name!r}"
            )

        if len(timewin) != 2:
            raise ValueError(
                f"Each time window must be (tmin, tmax); got {timewin}"
            )

        tmin, tmax = map(float, timewin)

        if tmin >= tmax:
            raise ValueError(
                f"Invalid time window {timewin_name}: "
                f"tmin={tmin}, tmax={tmax}"
            )

        if tmin < epochs_tmin - tolerance or tmax > epochs_tmax + tolerance:
            raise ValueError(
                f"Time window {timewin_name}=({tmin}, {tmax}) s exceeds "
                f"the epoch range [{epochs_tmin}, {epochs_tmax}] s."
            )

        print(f"Cropping time window {timewin_name}: {tmin} to {tmax} s")
        epochs_t = epochs.copy().crop(
            tmin=tmin,
            tmax=tmax,
            include_tmax=True,
        )

        try:
            yield timewin_name, epochs_t
        finally:
            del epochs_t
            gc.collect()


def sub_frequency_split(
    epochs,
    NF_freq_list,
    BG_list,
    BG_name_list,
    n_jobs=1,
):
    """Filter epochs for each band and yield its name and result.

    Copy and load the input epochs, then apply IIR notch filters to all
    EEG channels. Validate each band name and cutoff, copy the notched
    epochs, and apply the relevant IIR high-pass, low-pass, or band-pass
    filter. Each iteration yields a band name and full-length epochs.
    No files are saved.

    Args:
        epochs: MNE Epoch object to split by frequency band.
        NF_freq_list: IIR notch frequencies in Hz.
        BG_list: Frequency bands, each a two-element ``(l_freq,
            h_freq)`` sequence in Hz. Either cutoff may be ``None``,
            but not both.
        BG_name_list: Names corresponding to ``BG_list``. Each name
            must be a nonempty string.
        n_jobs: Number of parallel jobs for notch and band filtering.
            Defaults to 1.

    Yields:
        A ``(BG_name, epochs_BG)`` pair containing the band name and
        filtered epochs.

    Raises:
        ValueError: If the band and name lists have different lengths.
        ValueError: If ``BG_list`` is empty.
        ValueError: If the input epochs have no EEG channels.
        ValueError: If a band name is not a nonempty string.
        ValueError: If a band does not have exactly two cutoffs.
        ValueError: If both cutoffs are ``None``.
        ValueError: If a cutoff is outside ``(0, Nyquist)``.
        ValueError: If the lower cutoff is at or above the upper cutoff.
    """
    if len(BG_list) != len(BG_name_list):
        raise ValueError(
            "BG_list and BG_name_list lengths differ: "
            f"{len(BG_list)} != {len(BG_name_list)}"
        )

    if len(BG_list) == 0:
        raise ValueError("BG_list cannot be empty")

    epochs_notched = epochs.copy().load_data()

    try:
        picks = mne.pick_types(
            epochs_notched.info,
            eeg=True,
            exclude=[],
        )

        if len(picks) == 0:
            raise ValueError(
                "No EEG channels found in the clean epochs. "
                "Current channel types: "
                f"{epochs_notched.get_channel_types(unique=True)}"
            )

        sfreq = float(epochs_notched.info["sfreq"])
        nyquist = sfreq / 2.0

        print(f"EEG channels selected for filtering: {len(picks)}")
        print(f"Sampling rate: {sfreq:g} Hz")
        print(f"Nyquist frequency: {nyquist:g} Hz")

        apply_iir_notch_filters(
            epochs=epochs_notched,
            freqs=NF_freq_list,
            picks=picks,
            n_jobs=n_jobs,
        )

        for BG_name, BG_val in zip(BG_name_list, BG_list):
            if not isinstance(BG_name, str) or not BG_name.strip():
                raise ValueError(
                    f"Band name must be a nonempty string; got {BG_name!r}"
                )

            if len(BG_val) != 2:
                raise ValueError(
                    f"Each band must be (l_freq, h_freq); got {BG_val}"
                )

            l_freq, h_freq = BG_val
            l_freq = None if l_freq is None else float(l_freq)
            h_freq = None if h_freq is None else float(h_freq)

            if l_freq is None and h_freq is None:
                raise ValueError(
                    f"Band {BG_name} cannot have both cutoffs set to None."
                )

            if l_freq is not None and not 0 < l_freq < nyquist:
                raise ValueError(
                    f"Band {BG_name}: l_freq={l_freq} Hz must be within "
                    f"(0, {nyquist}) Hz."
                )

            if h_freq is not None and not 0 < h_freq < nyquist:
                raise ValueError(
                    f"Band {BG_name}: h_freq={h_freq} Hz must be within "
                    f"(0, {nyquist}) Hz."
                )

            if (
                l_freq is not None
                and h_freq is not None
                and l_freq >= h_freq
            ):
                raise ValueError(
                    f"Invalid frequency range for band {BG_name}: "
                    f"({l_freq}, {h_freq}) Hz."
                )

            print(
                f"Filtering band {BG_name}: "
                f"{l_freq} to {h_freq} Hz"
            )

            epochs_BG = epochs_notched.copy()
            epochs_BG.filter(
                l_freq=l_freq,
                h_freq=h_freq,
                method="iir",
                iir_params=CONFIG["BP_iir_params"],
                phase="zero",
                picks=picks,
                n_jobs=n_jobs,
            )

            try:
                yield BG_name, epochs_BG
            finally:
                del epochs_BG
                gc.collect()

    finally:
        del epochs_notched
        gc.collect()
