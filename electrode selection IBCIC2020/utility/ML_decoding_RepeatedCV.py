# -*- coding: utf-8 -*-
"""Step 3 data loading, hyperparameter search, LOSO, and group statistics.

Last modified: 2026-10-06
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path

from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, clone, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GridSearchCV, ParameterGrid, RepeatedStratifiedKFold
    )

from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    balanced_accuracy_score, cohen_kappa_score, make_scorer
    )


from .electrode_selection import (
    RANK_SORT_DECIMALS,
    calculate_redundancy_by_method,
    epoch_to_array,
)
from typing import Literal, Optional


__all__ = [
    "LogPowerFeatureTransformer",
    "build_rf_pipeline",
    "load_condition_common_channels",
    "load_subject_all_common_channel_data",
    "grid_search_records_match_param_grid",
    "sklearn_train_valid_grid_search",
    "select_best_hyperparams_from_sklearn_records",
    "load_params_from_csv",
    "rank_channels_from_loso_training",
    "evaluate_fixed_channel_set",
    "build_analysis_signature",
    "evaluate_selected_K_task",
    "evaluate_random_K_task",
    "add_all_channel_deltas",
    "summarize_subject_random_baseline",
    "summarize_group_randomization_test",
    "add_across_k_fdr_correction",
    "summarize_loso_channel_performance",
    "summarize_group_critical_k",
    "build_critical_montage",
]

#%% 1. Feature extraction and classification pipeline

class LogPowerFeatureTransformer(BaseEstimator, TransformerMixin):
    """Convert variance along the last signal axis to log-power features.

    Input usually has shape (trials, electrodes, time points). The
    transform removes time, yielding one feature per trial and electrode.
    This class learns no parameters from training data.

    Attributes:
        eps: Small value added to variance to avoid log of zero.
    """

    def __init__(self, eps=1e-12):
        # Store the parameter for transform.
        self.eps = eps

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """Compute variance along the last axis, then take log base 10.

        Args:
            X: Array-like input with time on the last axis; usually
                shaped (trials, electrodes, time points).

        Returns:
            np.ndarray: Log-power features with shape X.shape[:-1].
        """
        # Use variance over time as an approximate mean-power feature.
        ave_power = np.var(X, axis=-1)

        # Add eps before taking log base 10 to avoid log of zero.
        log_power = np.log10(ave_power + self.eps)

        # Return features without the time axis.
        return log_power


def build_rf_pipeline(
    *,
    n_estimators: int = 1000,
    criterion: str = "gini",
    max_depth: int | None = None,
    min_samples_split: int | float = 2,
    min_samples_leaf: int | float = 1,
    max_features: str | float | int | None = "sqrt",
    bootstrap: bool = True,
    class_weight: str | dict | None = "balanced",
    n_jobs: int | None = 1,
    random_state: int | None = 42,
) -> Pipeline:
    """Build a log-power, scaling, and random-forest pipeline.

    Data pass through LogPowerFeatureTransformer, StandardScaler, and
    RandomForestClassifier. Scaling preserves the existing experiment
    workflow, though random forests are usually scale-insensitive.

    Args:
        n_estimators: Number of trees in the forest.
        criterion: Measure of decision-tree split quality.
        max_depth: Maximum tree depth; None leaves it unlimited.
        min_samples_split: Minimum count or fraction to split a node.
        min_samples_leaf: Minimum count or fraction in a leaf.
        max_features: Count or fraction of features considered per split.
        bootstrap: Whether each tree uses sampling with replacement.
        class_weight: Class weights; "balanced" uses training frequencies.
        n_jobs: Parallel forest jobs, independent of outer CV jobs.
        random_state: Forest random seed; None leaves it unspecified.

    Returns:
        Pipeline: Log-power transform, scaling, and forest classification.
    """
    # Connect feature transform, scaling, and classifier in order.
    return Pipeline(
        steps=[
            # Convert each electrode time series to one log-power feature.
            ("Log_power", LogPowerFeatureTransformer()),
            ("Scaler", StandardScaler(with_mean=True, with_std=True,),),
            ( "RF",
                # Create the forest with the supplied parameters.
                RandomForestClassifier(
                    n_estimators=n_estimators,        # Tree count
                    criterion=criterion,              # Split criterion
                    max_depth=max_depth,              # Maximum depth
                    min_samples_split=min_samples_split,  # Split minimum
                    min_samples_leaf=min_samples_leaf,    # Leaf minimum
                    max_features=max_features,        # Features per split
                    bootstrap=bootstrap,              # Replacement sampling
                    class_weight=class_weight,        # Class weights
                    n_jobs=n_jobs,                    # Internal parallelism
                    random_state=random_state,        # Random seed
                ),
            ),
        ]
    )


def _new_transformer(transformer: Any | None) -> Any:
    """Create or obtain a feature transformer from the input form.

    Create a default when absent, instantiate a class or factory, clone
    a scikit-learn-compatible instance, or return another object as is.

    Args:
        transformer: Transformer class, factory, instance, or None.

    Returns:
        Transformer object to use for evaluation.
    """
    # Create the default log-power transformer when unspecified.
    if transformer is None:
        return LogPowerFeatureTransformer()

    # Instantiate a transformer class without arguments.
    if isinstance(transformer, type):
        return transformer()

    # Clone an instance supporting scikit-learn's parameter interface.
    if hasattr(transformer, "get_params"):
        return clone(transformer)

    # Call a factory to create a transformer.
    if callable(transformer) and not hasattr(transformer, "fit_transform"):
        return transformer()

    # Return any other object unchanged.
    return transformer


#%% 2. CSV/JSON output and experiment data loading

def _save_csv(
    frame: pd.DataFrame,
    path: Path,
    *,
    atomic: bool = False,
) -> str:
    """Save CSV without an index and with UTF-8 BOM; optionally atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_suffix(path.suffix + ".tmp") if atomic else path
    frame.to_csv(target, index=False, encoding="utf-8-sig")
    if atomic:
        target.replace(path)
    return str(path)


def _save_manifest(manifest: dict[str, Any], path: Path) -> None:
    """Save a JSON manifest with consistent encoding and indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)


def load_condition_common_channels(
    condition_name: str,
    *,
    subject_list: Sequence[int],
    scores_dir: str | Path,
    ref_info_path: str | Path,
    electrode_column: str = "ch_names",
) -> list[str]:
    """Find shared electrodes across subjects in reference MNE Info order.

    Read each subject's electrode-score CSV for the condition, intersect
    channel names, and order them by reference Info ``ch_names``.

    Args:
        condition_name: Nonempty condition name used in score filenames.
        subject_list: Nonempty sequence of distinct subject IDs.
        scores_dir: Directory of subject score CSVs named
            ``subXX_{condition_name}_results.csv``.
        ref_info_path: Reference MNE Info path for channel order.
        electrode_column: Channel-name column in score CSVs; defaults
            to ``"ch_names"``.

    Returns:
        Shared channel names in reference MNE Info order.

    Raises:
        ValueError: If the condition, subjects, or channel names are
            invalid, no channels are shared, or reference Info lacks one.
        FileNotFoundError: If a score CSV or reference Info is missing.
    """
    # Condition name must remain nonempty after stripping whitespace.
    if not isinstance(condition_name, str) or not condition_name.strip():
        raise ValueError("condition_name must be a nonempty string.")

    # Convert subject IDs to integers for duplicates and filenames.
    subjects = [int(subject) for subject in subject_list]

    # At least one subject is needed for an electrode intersection.
    if not subjects:
        raise ValueError("subject_list cannot be empty.")

    # Read each subject only once.
    if len(subjects) != len(set(subjects)):
        raise ValueError("subject_list cannot contain duplicate subjects.")

    # Normalize the score directory path type.
    scores_dir = Path(scores_dir)

    # Initialize from the first subject, then intersect subsequent sets.
    common_channels: set[str] | None = None

    for subject in subjects:
        # Locate the score file by subject and condition.
        score_path = scores_dir / (
            f"sub{subject:02d}_{condition_name}_results.csv"
        )

        if not score_path.is_file():
            raise FileNotFoundError(
                f"Missing subject electrode-score file: {score_path}"
            )

        # Read this subject's scores and check the channel-name column.
        frame = pd.read_csv(score_path)
        if electrode_column not in frame.columns:
            raise ValueError(
                f"{score_path.name} lacks channel-name column: "
                f"{electrode_column}"
            )

        channels = frame[electrode_column]

        # Empty or missing names cannot be compared as electrode sets.
        if channels.empty or channels.isna().any():
            raise ValueError(
                f"{score_path.name}: {electrode_column} is empty or has "
                "missing values."
            )

        # Convert names to strings and find duplicates in this file.
        channels = channels.astype(str)
        duplicated = (
            channels[channels.duplicated(keep=False)]
            .unique().tolist()
        )
        if duplicated:
            raise ValueError(f"{score_path.name} has duplicate channels: "
                             f"{duplicated}")

        # Start with the first subject and narrow the intersection.
        channel_set = set(channels)
        common_channels = (
            channel_set
            if common_channels is None
            else common_channels & channel_set
        )

    # An empty intersection means no electrode is shared by all subjects.
    if not common_channels:
        raise ValueError("No electrode is shared by all subjects here.")

    # Read reference Info to establish standard electrode order.
    ref_info_path = Path(ref_info_path)
    if not ref_info_path.is_file():
        raise FileNotFoundError(f"Missing reference Info: {ref_info_path}")

    reference_info = mne.io.read_info(ref_info_path, verbose="ERROR",)

    # All shared electrodes must appear in reference Info.
    missing_from_info = common_channels - set(reference_info.ch_names)
    if missing_from_info:
        raise ValueError(
            "Shared electrodes missing from reference Info: "
            f"{sorted(missing_from_info)}"
        )

    # Follow reference order and keep only shared electrodes.
    return [
        channel
        for channel in reference_info.ch_names
        if channel in common_channels
    ]


def load_subject_all_common_channel_data(
    *,
    sub_i: int,
    condition_name: str,
    common_channels: Sequence[str],
    epochs_folder_dir: str | Path,
    apply_car: bool = True,
    epochs_filename_template: str = (
        "sub{subject:02d}_{condition_name}-epo.fif"
    ),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load one subject's Epochs data on all shared electrodes.

    Locate the Epochs file by subject and condition, keep shared
    electrodes, optionally apply common average reference (CAR), and
    return a 3D EEG array, 1D labels, and dataset metadata.

    Args:
        sub_i: Subject ID; must be nonnegative after integer conversion.
        condition_name: Nonempty condition name for the filename.
        common_channels: Nonempty, unique shared channel names to keep.
        epochs_folder_dir: Directory containing Epochs files.
        apply_car: Whether to apply CAR on selected channels; requires
            at least two channels. Defaults to True.
        epochs_filename_template: Filename template with ``subject``
            and ``condition_name`` fields.

    Returns:
        Tuple containing:

        - ``X_subject``: EEG array shaped trials by channels by time.
        - ``y_subject``: 1D trial labels.
        - ``dataset_row``: File path, shape, classes, electrodes, and
          CAR status.

    Raises:
        ValueError: If inputs or shared channels are invalid, Epochs
            lack channels, converted data have the wrong shape, or EEG
            data contain NaN or Inf.
        FileNotFoundError: If the Epochs file is missing.
    """
    # Convert subject ID to integer and require it to be nonnegative.
    subject = int(sub_i)
    if subject < 0:
        raise ValueError("sub_i must be a nonnegative integer.")

    # Condition name cannot be empty or whitespace only.
    if not isinstance(condition_name, str) or not condition_name.strip():
        raise ValueError("condition_name must be a nonempty string.")

    # Convert channel names to strings for validation and lookup.
    channels = [str(channel) for channel in common_channels]

    if not channels:
        raise ValueError("common_channels cannot be empty.")

    if len(channels) != len(set(channels)):
        raise ValueError("common_channels cannot contain duplicates.")

    # CAR over selected channels requires at least two channels.
    if apply_car and len(channels) < 2:
        raise ValueError("CAR over shared channels needs at least two.")

    # Fill the filename template with subject and condition.
    epochs_path = Path(epochs_folder_dir) / epochs_filename_template.format(
        subject=subject,
        condition_name=condition_name,
    )

    if not epochs_path.is_file():
        raise FileNotFoundError(
            f"Missing Epochs file for hyperparameter search: {epochs_path}"
        )

    # Read Epochs and preload data into memory.
    epochs = mne.read_epochs(
        epochs_path,
        preload=True,
        verbose="ERROR",
    )

    # List shared channels absent from Epochs before selecting.
    missing_channels = [
        channel
        for channel in channels
        if channel not in epochs.ch_names
    ]
    if missing_channels:
        raise ValueError(
            f"sub{subject:02d} Epochs lacks shared channels: "
            f"{missing_channels}"
        )

    # Copy Epochs and retain only requested shared channels.
    selected_epochs = epochs.copy().pick(channels)

    # Compute CAR only on the retained shared channels.
    if apply_car:
        selected_epochs.set_eeg_reference(
            "average",
            projection=False,
            verbose="ERROR",
        )

    # Convert to EEG arrays and labels; ignore the third return value.
    X_subject, y_subject, _ = epoch_to_array(selected_epochs)

    # Normalize array types and flatten labels to 1D.
    X_subject = np.asarray(X_subject)
    y_subject = np.asarray(y_subject).reshape(-1)

    # Check EEG dimensions, trial count, and channel count.
    if X_subject.ndim != 3 or X_subject.shape[:2] != (
        y_subject.size,
        len(channels),
    ):
        raise ValueError(
            "Converted Epochs must have shape "
            "n_trials × n_channels × n_times and match label and "
            "shared-channel counts."
        )

    # Reject EEG data containing NaN or infinity.
    if not np.isfinite(X_subject).all():
        raise ValueError(f"sub{subject:02d} EEG data contain NaN or Inf.")

    # Count trials for each class label.
    classes, class_counts = np.unique(y_subject, return_counts=True,)

    # Collect this subject's source, shape, classes, and preprocessing.
    dataset_row = {
        "condition_name": condition_name,
        "subject": subject,
        "subject_name": f"sub{subject:02d}",
        "epochs_path": str(epochs_path),
        "n_trials": int(X_subject.shape[0]),
        "n_channels": int(X_subject.shape[1]),
        "n_times": int(X_subject.shape[2]),
        "n_classes": int(classes.size),

        # Use matching class order and semicolons for CSV-friendly fields.
        "class_labels": ";".join(map(str, classes.tolist())),
        "class_counts": ";".join(map(str, class_counts.tolist())),

        # Preserve the supplied shared-channel order.
        "common_channels": ";".join(channels),
        "car_applied": bool(apply_car),
    }

    return X_subject, y_subject, dataset_row


#%% 3. Random-forest hyperparameter search and selection

def _safe_name(name: Any, max_len: int = 80) -> str:
    """Convert an experiment name to a directory-safe string.

    Args:
        name: Experiment name, converted to a stripped string.
        max_len: Maximum length of the returned name.

    Returns:
        str: Sanitized name, or "experiment" if empty.
    """
    # Replace runs outside letters, digits, underscores, and hyphens.
    value = re.sub(r"[^\w\-]+", "_", str(name).strip())

    # Truncate to max_len; use the default if empty.
    return value[:max_len] or "experiment"


def _json_dumps(value: Any) -> str:
    """Serialize parameters as JSON for comparison and storage.

    Args:
        value: Parameters or other data to serialize.

    Returns:
        str: JSON with sorted keys; unsupported objects become strings.
    """
    # Retain non-ASCII text, sort keys, and stringify unsupported values.
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, default=str,
    )


def _normalize_param_grid(
    param_grid: dict[str, Any] | list[dict[str, Any]],
) -> dict[str, list[Any]] | list[dict[str, list[Any]]]:
    """Wrap fixed parameter values as single-item candidate lists.

    Keep lists, convert tuples and NumPy arrays to lists, and treat
    other values as fixed candidates. Preserve dict versus list input.

    Args:
        param_grid: One parameter grid or a list of grids.

    Returns:
        dict[str, list[Any]] | list[dict[str, list[Any]]]:
            Grid with candidate lists for every parameter.
    """
    # Wrap a single dict to process every grid uniformly.
    input_grids = (
        [param_grid]
        if isinstance(param_grid, dict)
        else list(param_grid)
    )

    # Collect normalized parameter grids.
    normalized_grids = []

    # Process each input grid separately.
    for grid in input_grids:
        # Keep lists, convert tuples and arrays, and wrap scalars.
        normalized_grids.append({
            name: (
                values if isinstance(values, list)
                else list(values) if isinstance(values, (tuple, np.ndarray))
                else [values]
            )
            for name, values in grid.items()
        })

    # Return a dict for dict input or a list for list input.
    return (
        normalized_grids[0]
        if isinstance(param_grid, dict)
        else normalized_grids
    )


def grid_search_records_match_param_grid(
    records_path: str | Path,
    param_grid: dict[str, Any] | list[dict[str, Any]],
    *,
    n_splits: int,
    n_repeats: int,
    sub_idx: int,
) -> bool:
    """Check that search records cover parameter sets and CV folds.

    Check parameter combinations, subject ID, and repeat and fold IDs
    for each set. Do not check data, seed, metric, or score values.

    Args:
        records_path: CSV path for saved per-fold search records.
        param_grid: Parameter grid currently expected.
        n_splits: CV folds per repeat.
        n_repeats: Number of CV repeats.
        sub_idx: Current subject ID.

    Returns:
        bool: True if records and IDs match; False for missing or
        malformed files or a failed check.
    """
    # Expand the grid and serialize each parameter set for comparison.
    expected_params = {
        _json_dumps(params)
        for params in ParameterGrid(_normalize_param_grid(param_grid))
    }

    # An empty grid has no records to reuse.
    if not expected_params:
        return False

    try:
        # Read only the four columns required for this check.
        records = pd.read_csv(
            records_path,
            usecols=["sub_idx", "params_json", "repeated_idx", "fold_idx"],
        )

        # Empty records or missing values prevent reuse.
        if records.empty or records.isna().any().any():
            return False

        # Saved parameter sets must match the expanded grid exactly.
        if set(records["params_json"].astype(str)) != expected_params:
            return False

        # Every record must belong to the current subject.
        if not (records["sub_idx"].astype(int) == int(sub_idx)).all():
            return False

        # Build expected (repeat, fold) pairs for each parameter set.
        expected_splits = {
            (repeat, fold)
            for repeat in range(1, int(n_repeats) + 1)
            for fold in range(1, int(n_splits) + 1)
        }

        # Check each set for complete, nonduplicated CV folds.
        for _, group in records.groupby("params_json"):
            # Extract saved repeat and fold IDs for this set.
            actual_splits = set(zip(
                group["repeated_idx"].astype(int),
                group["fold_idx"].astype(int),
            ))

            # Both row count and ID set must match to rule out duplicates.
            if (
                len(group) != len(expected_splits)
                or actual_splits != expected_splits
            ):
                return False

    # Unreadable files or unparseable fields are not reusable.
    except (
        OSError,
        ValueError,
        KeyError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ):
        return False

    # All parameter sets and CV folds pass.
    return True


def _parameter_id(params: dict[str, Any], param_idx: int) -> str:
    """Build a short ID from parameter index and contents.

    Args:
        params: Model parameter set to evaluate.
        param_idx: Index of that parameter set.

    Returns:
        str: ID with a four-digit index and parameter digest.
    """
    # Hash stable serialization and keep ten hexadecimal characters.
    digest = hashlib.md5(
        _json_dumps(params).encode("utf-8")
    ).hexdigest()[:10]

    # Combine index and digest into a record-friendly parameter ID.
    return f"param_{param_idx:04d}_{digest}"


def _sample_std(values: Sequence[float]) -> float:
    """Calculate sample standard deviation.

    Use ddof=1; return 0.0 for fewer than two values.

    Args:
        values: Numeric values to summarize.

    Returns:
        float: Sample standard deviation, or 0.0 for zero or one value.
    """
    # Convert to floats for NumPy calculations.
    array = np.asarray(values, dtype=float)

    # ddof=1 requires two values; otherwise return 0.0.
    return float(array.std(ddof=1)) if array.size > 1 else 0.0


def sklearn_train_valid_grid_search(
    X: np.ndarray,
    y: np.ndarray,
    estimator: BaseEstimator,
    param_grid: dict[str, Any] | list[dict[str, Any]],
    save_dir: str | Path,
    *,
    scoring: str | Callable = "balanced_accuracy",
    n_splits: int = 5,
    n_repeats: int = 1,
    random_state: int = 42,
    sub_idx: int | None = None,
    experiment_name: str = "sklearn_train_valid_grid_search",
    n_jobs: int | None = None,
    verbose: int = 1,
) -> dict[str, Any]:
    """Search one subject's hyperparameters and save fold and grid results.

    Use repeated stratified CV for each parameter set. ``valid_score``
    comes from GridSearchCV split*_test_score for held-out CV folds,
    not an independent test set. With refit=False, no final model is fit.

    Args:
        X: Feature array with samples on the first axis.
        y: Class labels aligned with X samples.
        estimator: Estimator or Pipeline to search.
        param_grid: Grid of fixed or candidate values.
        save_dir: Base directory for results.
        scoring: Cross-validation scoring method.
        n_splits: Stratified CV folds per repeat.
        n_repeats: Number of CV repeats.
        random_state: Seed for CV splits.
        sub_idx: Subject ID, or None if unspecified.
        experiment_name: Experiment directory appended to save_dir.
        n_jobs: Number of parallel GridSearchCV jobs.
        verbose: Search logging level.

    Returns:
        dict[str, Any]: records_df by fold, results_df by parameter set,
        and a manifest of output paths and settings.

    Raises:
        ValueError: If sample or class counts, CV settings, or grid fail
            validation.
    """
    # 1. Normalize shapes and validate stratified CV feasibility.
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    if X.shape[0] != y.size:
        raise ValueError("X and y must have the same sample count.")

    n_splits = int(n_splits)
    n_repeats = int(n_repeats)

    if n_splits < 2 or n_repeats < 1:
        raise ValueError("n_splits must be >= 2 and n_repeats >= 1.")

    classes, class_counts = np.unique(y, return_counts=True)

    if classes.size < 2:
        raise ValueError("Classification CV needs at least two classes.")

    if n_splits > int(class_counts.min()):
        raise ValueError(
            f"n_splits={n_splits} exceeds the smallest class count "
            f"{int(class_counts.min())}."
        )

    # 2. Wrap fixed scalars, expand, and validate the parameter grid.
    param_grid = _normalize_param_grid(param_grid)
    params_list = list(ParameterGrid(param_grid))

    if not params_list:
        raise ValueError("param_grid cannot be empty.")

    output_dir = Path(save_dir) / _safe_name(experiment_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 3. Run the same repeated CV and keep training and validation scores.
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        refit=False,
        return_train_score=True,
        error_score="raise",
        verbose=verbose,
    )

    search.fit(X, y)
    cv_results = pd.DataFrame(search.cv_results_)

    # 4. Serialize result parameter dicts as JSON before saving CSV.
    raw_results = cv_results.copy()
    raw_results["params"] = raw_results["params"].map(_json_dumps)

    raw_results_csv = _save_csv(
        raw_results,
        output_dir / "grid_search_cv_results.csv",
    )

    # 5. Build per-fold records and summaries for each parameter set.
    n_cv_splits = n_splits * n_repeats
    record_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    
    train_columns = [f"split{i}_train_score" for i in range(n_cv_splits)]
    valid_columns = [f"split{i}_test_score" for i in range(n_cv_splits)]

    for zero_param_idx, params in enumerate(cv_results["params"]):
        # Output indices start at 1; parameter IDs also contain a digest.
        param_idx = zero_param_idx + 1
        param_id = _parameter_id(params, param_idx)
        params_json = _json_dumps(params)

        # split*_test_score is a CV validation fold, not independent test.
        train_scores = cv_results.loc[
            zero_param_idx, train_columns
        ].to_numpy(dtype=float)
    
        valid_scores = cv_results.loc[
            zero_param_idx, valid_columns
        ].to_numpy(dtype=float)
        
        # Save one row per parameter set, repeat, and fold.
        for split_idx, (train_score, valid_score) in enumerate(
            zip(train_scores, valid_scores, strict=True)
        ):
            record_rows.append(
                {
                    "sub_idx": int(sub_idx) if sub_idx is not None else np.nan,
                    "param_idx": param_idx,
                    "param_id": param_id,
                    "params_json": params_json,
                    "repeated_idx": split_idx // n_splits + 1,
                    "fold_idx": split_idx % n_splits + 1,
                    "train_score": float(train_score),
                    "valid_score": float(valid_score),
                }
            )

        # Summarize training and validation means and sample deviations.
        summary_rows.append(
            {
                "rank_valid": int(
                    cv_results.loc[zero_param_idx, "rank_test_score"]
                ),
                "param_idx": param_idx,
                "param_id": param_id,
                "params_json": params_json,
                "train_score_mean": float(train_scores.mean()),
                "train_score_std": _sample_std(train_scores),
                "valid_score_mean": float(valid_scores.mean()),
                "valid_score_std": _sample_std(valid_scores),
                "n_cv_splits": n_cv_splits,
            }
        )

    records_df = pd.DataFrame(record_rows)

    results_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["rank_valid", "param_idx"], kind="mergesort")
        .reset_index(drop=True)
    )

    # 6. Save fold records and parameter summaries by validation rank.
    records_csv = _save_csv(
        records_df,
        output_dir / "grid_search_records.csv",
    )

    results_csv = _save_csv(
        results_df,
        output_dir / "grid_search_results.csv",
    )

    # 7. Save settings and paths for later record checks.
    manifest = {
        "output_dir": str(output_dir),
        "records_csv": records_csv,
        "results_csv": results_csv,
        "raw_cv_results_csv": raw_results_csv,
        "scoring": str(scoring),
        "n_params": len(params_list),
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "n_cv_splits": n_cv_splits,
        "random_state": int(random_state),
        "splitter": "RepeatedStratifiedKFold",
        "search": "GridSearchCV",
        "independent_test_set": False,
    }

    _save_manifest(manifest, output_dir / "search_manifest.json")

    return {
        "records_df": records_df,
        "results_df": results_df,
        "manifest": manifest,
    }


def _find_record_files(
    source: str | Path | Sequence[str | Path],
    pattern: str,
) -> list[Path]:
    """Find record files and deduplicate in first-appearance order.

    Include explicit files directly, search directories recursively by
    ``pattern``, and process source sequences in order.

    Args:
        source: File, directory, or a sequence of file and directory paths.
        pattern: Recursive filename pattern for directories, such as
            ``"grid_search_records.csv"``. Explicit files bypass it.

    Returns:
        Unique file paths in first-appearance order.

    Raises:
        FileNotFoundError: If a source path or all matching files are absent.
    """
    # Wrap a single path to process all sources uniformly.
    sources = [source] if isinstance(source, (str, Path)) else list(source)
    files: list[Path] = []

    for item in sources:
        path = Path(item)

        if path.is_file():
            # Include an explicitly supplied file.
            files.append(path)
        elif path.is_dir():
            # Search a directory recursively and sort its matched paths.
            files.extend(sorted(path.rglob(pattern)))
        else:
            # The path is neither an existing file nor a directory.
            raise FileNotFoundError(f"Record source does not exist: {path}")

    # Remove duplicate paths while retaining first appearance.
    unique_files = list(dict.fromkeys(files))

    if not unique_files:
        raise FileNotFoundError(f"No files found matching {pattern}.")

    return unique_files


def select_best_hyperparams_from_sklearn_records(
    records_source: str | Path | Sequence[str | Path],
    save_dir: str | Path,
    *,
    pattern: str = "grid_search_records.csv",
    subject_col: str = "sub_idx",
    min_subjects_for_group: int | None = None,
) -> dict[str, Any]:
    """Select group-level hyperparameters from subjects' fold records.

    Merge records, average folds per subject and parameter set, then
    aggregate subject means with equal weight. Rank sets by descending
    validation mean, ascending validation SD, then parameter index.

    Args:
        records_source: File, directory, or path sequence. Direct files
            bypass ``pattern``; directories are searched recursively.
        save_dir: Directory for summaries and selection manifest.
        pattern: Record filename pattern; defaults to
            ``"grid_search_records.csv"``.
        subject_col: Subject ID column without missing values; defaults
            to ``"sub_idx"``.
        min_subjects_for_group: Minimum subjects per parameter set for
            group selection. None disables this filter.

    Returns:
        Dictionary with:

        - ``records_df``: Combined fold records.
        - ``subject_param_summary``: Subject and parameter summaries.
        - ``group_param_summary``: Group summaries and selection ranks.
        - ``group_best``: Top-ranked parameter set.
        - ``manifest``: Input, output, and best-parameter metadata.

    Raises:
        FileNotFoundError: If record sources or files are missing.
        KeyError: If records lack required columns.
        ValueError: If IDs are missing, minimum subjects is below 1,
            or no parameter set meets that minimum.
    """
    # Find files; match pattern recursively within directories.
    files = _find_record_files(records_source, pattern)

    # Read records with source paths and rebuild a consecutive row index.
    records_df = pd.concat(
        [
            pd.read_csv(path).assign(source_file=str(path)) for path in files
        ],
        ignore_index=True,
    )

    # Identify fields required for subject and group summaries.
    required = {
        subject_col,
        "param_idx",
        "param_id",
        "params_json",
        "train_score",
        "valid_score",
    }

    # Report missing fields before aggregation.
    missing = required - set(records_df.columns)
    if missing:
        raise KeyError(f"Grid-search records lack columns: {sorted(missing)}")

    # Missing subject IDs cannot be assigned to a group.
    if records_df[subject_col].isna().any():
        raise ValueError(f"{subject_col} contains missing values.")

    # These three columns identify a parameter set for aggregation.
    parameter_columns = ["param_idx", "param_id", "params_json"]

    # First, aggregate folds by subject and parameter set. Group results
    # then give each subject one contribution.
    subject_summary = (
        records_df.groupby(
            [subject_col, *parameter_columns],
            as_index=False,
        )
        .agg(
            train_score_mean=("train_score", "mean"),
            train_score_std=("train_score", "std"),
            valid_score_mean=("valid_score", "mean"),
            valid_score_std=("valid_score", "std"),
            n_cv_splits=("valid_score", "size"),
        )
        # Fix display order for easier comparison.
        .sort_values([subject_col, "param_idx"], kind="mergesort")
        .reset_index(drop=True)
    )

    # Second, aggregate subject means by parameter set with equal weight.
    group_summary = (
        subject_summary.groupby(parameter_columns, as_index=False)
        .agg(
            train_score_group_mean=("train_score_mean", "mean"),
            train_score_group_std=("train_score_mean", "std"),
            valid_score_group_mean=("valid_score_mean", "mean"),
            valid_score_group_std=("valid_score_mean", "std"),
            valid_score_group_median=("valid_score_mean", "median"),
            n_subjects=(subject_col, "nunique"),
        )
    )

    # Keep sets covering the required number of subjects.
    if min_subjects_for_group is not None:

        min_subjects = int(min_subjects_for_group)

        if min_subjects < 1:
            raise ValueError("min_subjects_for_group must be at least 1.")

        # Copy the filtered DataFrame to make it independent.
        group_summary = group_summary.loc[
            group_summary["n_subjects"] >= min_subjects
        ].copy()

    # No candidates means no best group parameter set.
    if group_summary.empty:
        raise ValueError("No parameter set meets the minimum subject count.")

    # Third, sort by validation mean descending, SD ascending, then ID.
    # Stable sorting retains complete ties and places missing values last.
    group_summary = (
        group_summary.sort_values(
            [
                "valid_score_group_mean",
                "valid_score_group_std",
                "param_idx",
            ],
            ascending=[False, True, True],
            kind="mergesort",
            na_position="last",
        )
        .reset_index(drop=True)
    )

    # Insert one-based selection ranks in the first column.
    group_summary.insert(
        0,
        "selection_rank",
        np.arange(1, len(group_summary) + 1),
    )

    # Use the first sorted row as the best group parameter set.
    group_best = group_summary.head(1).copy()

    # Create the result directory.
    output_dir = Path(save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save full records and summaries and collect their paths.
    output_paths = {
        # All merged fold records.
        "all_records_csv": _save_csv(
            records_df,
            output_dir / "all_grid_search_records_merged.csv",
        ),
        # Score summary by subject and parameter set.
        "subject_param_summary_csv": _save_csv(
            subject_summary,
            output_dir / "subject_param_summary.csv",
        ),
        # Group statistics and selection rank for each set.
        "group_param_summary_csv": _save_csv(
            group_summary,
            output_dir / "group_param_summary.csv",
        ),
        # Top group parameter set and its statistics.
        "group_best_params_csv": _save_csv(
            group_best,
            output_dir / "group_best_params.csv",
        ),
    }

    # Get the best row for the metadata manifest.
    best_row = group_best.iloc[0]

    # Collect sources, output paths, metric, and best parameters.
    manifest = {
        # All record files read for this run.
        "record_files": [str(path) for path in files],
        # Put saved CSV paths at the top level of the manifest.
        **output_paths,
        "selection_metric": "valid_score_group_mean",
        "group_best_param_id": str(best_row["param_id"]),
        "group_best_params": json.loads(best_row["params_json"]),
        "n_subjects": int(best_row["n_subjects"]),
    }

    # Write the metadata manifest as UTF-8 JSON.
    _save_manifest(manifest, output_dir / "selection_manifest.json")

    # Return records, two summary levels, best set, and metadata.
    return {
        "records_df": records_df,
        "subject_param_summary": subject_summary,
        "group_param_summary": group_summary,
        "group_best": group_best,
        "manifest": manifest,
    }


def load_params_from_csv(
    csv_path: str | Path,
    ica_type: str,
    timewin_name: str,
    BG_name: str,
    selection_rank: int | None = 1,
) -> tuple[dict[str, Any], pd.Series]:
    """Load uniquely matching parameters for a condition from a CSV.

    Filter by ICA type, time window, and band name, plus selection rank
    when specified. Exactly one row must match.

    Args:
        csv_path: Parameter-summary CSV path.
        ica_type: ICA type to match.
        timewin_name: Time-window name to match.
        BG_name: Frequency-band name to match.
        selection_rank: Rank to match; None disables rank filtering.
            Defaults to 1.

    Returns:
        Parameter dict decoded from ``params_json`` and its original row.

    Raises:
        FileNotFoundError: If the CSV is missing.
        KeyError: If columns needed for filtering or parsing are missing.
        ValueError: If zero or multiple rows match, JSON cannot be parsed,
            or the parsed value is not a dict.
    """
    # Read the condition-level parameter summary.
    df = pd.read_csv(csv_path)

    # These columns identify the condition and parameter values.
    required = {"ica_type", "timewin_name", "BG_name", "params_json"}

    # Require the rank column when filtering by rank.
    if selection_rank is not None:
        required.add("selection_rank")

    # Check columns before filtering to give a clear error.
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Parameter-summary CSV lacks columns: {sorted(missing)}")

    # Match ICA type, time window, and band name.
    mask = (
        df["ica_type"].eq(ica_type)
        & df["timewin_name"].eq(timewin_name)
        & df["BG_name"].eq(BG_name)
    )

    # Add rank filtering only when explicitly specified.
    if selection_rank is not None:
        mask &= df["selection_rank"].eq(int(selection_rank))

    # Select rows satisfying all conditions.
    matched = df.loc[mask]

    # Parameters must be unique; distinguish zero from multiple matches.
    if len(matched) != 1:
        if matched.empty:
            # Show available conditions to diagnose a missing match.
            columns = ["ica_type", "timewin_name", "BG_name"]
            if "selection_rank" in df.columns:
                columns.append("selection_rank")

            # Remove duplicate conditions for a shorter message.
            available = df[columns].drop_duplicates().to_string(index=False)

            raise ValueError(
                "No matching parameter set found.\n"
                f"Requested: ica_type={ica_type}, "
                f"timewin_name={timewin_name}, BG_name={BG_name}, "
                f"selection_rank={selection_rank}\n\n"
                f"Available conditions:\n{available}"
            )

        # Multiple rows mean the filters do not identify one parameter set.
        raise ValueError("Multiple parameter rows match; refine the filters.")

    # Get the single matching original row.
    row = matched.iloc[0]

    # Parse the row's JSON string as a Python object.
    params = json.loads(row["params_json"])

    # Downstream code requires a parameter-name-to-value mapping.
    if not isinstance(params, dict):
        raise ValueError("params_json did not decode to a parameter dict.")

    return params, row


#%% 4. Repeated stratified CV and fixed-electrode evaluation

def _cv_descriptive_summary(
    values: np.ndarray,
) -> tuple[float, float, float]:
    """Compute mean, median, and sample SD of CV scores.

    Args:
        values: One-dimensional CV score array.

    Returns:
        Mean, median, and sample SD; SD is 0.0 for one score.

    Raises:
        ValueError: If scores are empty or contain NaN or Inf.
    """
    # Use floats for subsequent statistics.
    values = np.asarray(values, dtype=float)

    # An empty array has no descriptive statistics.
    if values.size == 0:
        raise ValueError("CV scores cannot be empty.")

    # Reject NaN and infinity to prevent invalid summaries.
    if not np.isfinite(values).all():
        raise ValueError("CV scores contain NaN or Inf.")

    # Compute two measures of central tendency.
    mean_value = float(np.mean(values))
    median_value = float(np.median(values))

    # Compute sample SD with ddof=1 when possible. This only describes
    # variation across CV splits.
    if values.size > 1:
        std_value = float(np.std(values, ddof=1))
    else:
        std_value = 0.0

    return mean_value, median_value, std_value


def evaluate_repeated_stratified_bac(
    X: np.ndarray,
    y: np.ndarray,
    estimator: Any,
    *,
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = 42,
    n_jobs: Optional[int] = None,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Evaluate balanced accuracy and Cohen's kappa with repeated CV.

    Compute both metrics on the same stratified splits. Put feature
    transforms and scaling inside the estimator Pipeline so each
    training fold fits preprocessing independently.

    Means, medians, and SDs describe the CV score distribution. Because
    training data overlap across folds and repeats, no standard error
    or confidence interval is calculated from fold scores.

    Args:
        X: Samples on the first axis.
        y: Class labels aligned with X's first axis.
        estimator: scikit-learn estimator or Pipeline to evaluate.
        n_splits: Target folds per repeat, reduced to the smallest class
            count if necessary. Defaults to 5.
        n_repeats: Number of repeats; defaults to 10.
        random_state: Seed for repeated stratified CV; defaults to 42.
        n_jobs: Parallel jobs for ``cross_validate``; defaults to None.

    Returns:
        Pair containing:

        - ``summary``: Means, medians, fold sample SDs, CV settings,
          and class information for both metrics.
        - ``raw_scores``: Scores and IDs for every repeat and fold.

    Raises:
        ValueError: If sample and label counts differ, CV settings or
            class counts are invalid, or scores contain NaN or Inf.
    """
    # Normalize inputs and flatten labels to one dimension.
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    # Each sample needs one label.
    if X.shape[0] != y.size:
        raise ValueError("X sample count must match length of y.")

    # Stratified CV needs at least two folds.
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    # Require at least one repeat.
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1.")

    # Count classes and samples per class.
    classes, class_counts = np.unique(y, return_counts=True,)

    # Balanced accuracy needs at least two classes.
    if classes.size < 2:
        raise ValueError("Balanced accuracy needs at least two classes.")

    n_classes = int(classes.size)

    # Uniform-guess chance accuracy is not the Pe term in kappa.
    chance_level = 1.0 / float(n_classes)

    # The smallest class count limits stratified fold count.
    min_class_count = int(class_counts.min())

    if min_class_count < 2:
        raise ValueError("Stratified CV needs two samples per class.")

    # Use the smaller of requested folds and minimum class count.
    effective_n_splits = min(int(n_splits), min_class_count,)

    # Create the repeated stratified CV splitter.
    cv = RepeatedStratifiedKFold(
        n_splits=effective_n_splits,
        n_repeats=int(n_repeats),
        random_state=random_state,
    )

    # Use the same CV splits for both metrics and unweighted kappa.
    scoring = {
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
        "cohen_kappa": make_scorer(cohen_kappa_score, weights=None),
    }

    # Score both metrics on each test fold; raise on fit failure.
    cv_results = cross_validate(
        estimator=estimator,
        X=X,
        y=y,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        return_train_score=False,
        error_score="raise",
    )

    # Extract fold test scores from cross_validate.
    bac_scores = np.asarray(
        cv_results["test_balanced_accuracy"],
        dtype=float,
    )
    kappa_scores = np.asarray(
        cv_results["test_cohen_kappa"],
        dtype=float,
    )

    # Nonfinite values cannot be summarized.
    if not np.isfinite(bac_scores).all():
        raise ValueError("Cross-validation BAC contains NaN or Inf.")

    if not np.isfinite(kappa_scores).all():
        raise ValueError("Cross-validation Cohen's kappa contains NaN or Inf.")

    # Summarize fold scores for each metric separately.
    bac_mean, bac_median, bac_std = _cv_descriptive_summary(bac_scores)
    kappa_mean, kappa_median, kappa_std = _cv_descriptive_summary(kappa_scores)

    # Summarize CV for this data and fixed channel set.
    summary = {
        # Balanced accuracy center and fold variation.
        "bac_mean": bac_mean,
        "bac_median": bac_median,
        "bac_std_cv": bac_std,

        # Cohen's kappa center and fold variation.
        "cohen_kappa_mean": kappa_mean,
        "cohen_kappa_median": kappa_median,
        "cohen_kappa_std_cv": kappa_std,

        # Chance accuracy for uniformly guessed classes.
        "chance_level": chance_level,

        # Number of scores, usually actual folds times repeats.
        "n_cv_scores": int(bac_scores.size),

        # Record effective CV settings and class information.
        "effective_n_splits": int(effective_n_splits),
        "n_repeats": int(n_repeats),
        "n_classes": n_classes,
        "min_class_count": min_class_count,
    }

    # Give every fold score a zero-based internal index.
    score_index = np.arange(bac_scores.size, dtype=int)

    # Arrange scores in a table by repeat and fold.
    raw_scores = pd.DataFrame(
        {
            # Public score IDs start at 1.
            "cv_score_index": score_index + 1,

            # Each block of effective_n_splits belongs to one repeat.
            "cv_repeat": (score_index // effective_n_splits + 1),

            # Fold numbering restarts at 1 within each repeat.
            "cv_fold": (score_index % effective_n_splits+ 1),

            # Store raw fold values for both metrics.
            "balanced_accuracy": bac_scores,
            "cohen_kappa": kappa_scores,

            # Attach the same chance level and class count to each row.
            "chance_level": np.full(
                bac_scores.size,
                chance_level,
                dtype=float,
            ),
            "n_classes": np.full(
                bac_scores.size,
                n_classes,
                dtype=int,
            ),
        }
    )

    return summary, raw_scores


def rank_channels_from_loso_training(
    subject_score_matrix: pd.DataFrame,
    held_out_subject: Any,
) -> pd.Series:
    """Rank channels using only the other subjects' rank_final_score.

    Round their mean, median, and sample SD to RANK_SORT_DECIMALS
    for comparison. Sort by mean descending, median descending,
    then SD ascending. Electrode name fixes a complete tie.
    Return the original, unrounded mean scores in this order.
    """
    if held_out_subject not in subject_score_matrix.index:
        raise KeyError(f"Held-out subject is absent: {held_out_subject}")
    if subject_score_matrix.shape[0] < 2:
        raise ValueError("LOSO needs at least two subjects.")
    if subject_score_matrix.isna().any().any():
        raise ValueError("subject_score_matrix has missing values.")

    training_scores = subject_score_matrix.drop(index=held_out_subject)
    statistics = pd.DataFrame({
        "mean": training_scores.mean(axis=0),
        "median": training_scores.median(axis=0),
        "std": training_scores.std(axis=0, ddof=1),
    })

    # Round only the copy used for ordering.
    comparison = statistics.round(RANK_SORT_DECIMALS)

    # With only one training subject, sample SD is undefined.
    # Put undefined SD last when mean and median tie.
    comparison["std"] = comparison["std"].fillna(np.inf)
    comparison["_electrode_name"] = statistics.index.astype(str)

    ordered_channels = comparison.sort_values(
        ["mean", "median", "std", "_electrode_name"],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).index

    return statistics.loc[ordered_channels, "mean"]


def evaluate_fixed_channel_set(
    held_out_epochs: Any,
    selected_channels: Sequence[str],
    *,
    estimator: BaseEstimator,
    apply_car: bool = True,
    cv_n_splits: int = 5,
    cv_n_repeats: int = 2,
    random_state: int = 42,
    n_jobs: int = 1,
    feature_transformer: Any | None = None,
    epoch_to_array_func: Callable = epoch_to_array,
    cv_evaluation_func: Callable = evaluate_repeated_stratified_bac,
    redundancy_method: str = "gaussian_rank",

) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate a predetermined electrode set with a shared workflow.

    For the fixed set, select channels, optionally apply CAR on those
    channels, convert Epochs to arrays, run repeated stratified CV,
    extract features, and compute inter-electrode redundancy.

    Top-K and random-K sets use the same postprocessing and evaluation,
    avoiding differences in CAR, CV, or redundancy computation.

    When enabled, CAR uses only ``selected_channels``. The supplied CV
    function evaluates the classifier, and the transformer extracts one
    feature per trial and selected electrode for redundancy calculation.

    Args:
        held_out_epochs: Epochs object supporting copy, pick,
            set_eeg_reference, and ch_names.
        selected_channels: Nonempty sequence of distinct channel names.
        estimator: scikit-learn estimator or pipeline for CV.
        apply_car: Whether to apply CAR to selected channels; requires
            at least two channels. Defaults to True.
        cv_n_splits: Folds per repeat; defaults to 5.
        cv_n_repeats: CV repeats; defaults to 2.
        random_state: CV random seed; defaults to 42.
        n_jobs: Parallel CV workers; defaults to 1.
        feature_transformer: Converts 3D time series to electrode-level
            features. None selects the default via _new_transformer.
        epoch_to_array_func: Converts Epochs to arrays and labels;
            defaults to epoch_to_array.
        cv_evaluation_func: Returns a CV summary and fold DataFrame;
            defaults to evaluate_repeated_stratified_bac.
        redundancy_method: Electrode-feature redundancy algorithm;
            defaults to ``gaussian_rank``.

    Returns:
        Pair of summary results and per-fold CV results:

        - A dict with trial and channel counts, names, CAR status,
          redundancy, and CV summary metrics.
        - The per-fold DataFrame returned by ``cv_evaluation_func``.

    Raises:
        ValueError: If selected channels are empty or duplicated, CAR
            has too few channels, Epochs lack channels, array shapes
            disagree, data or features are nonfinite, transformed
            features have the wrong shape, or redundancy is nonfinite.
    """
    # Convert channel names to strings for consistent lookup and storage.
    selected_channels = [str(channel) for channel in selected_channels]

    # Count channels in the set to evaluate.
    n_selected = len(selected_channels)

    # The channel set cannot be empty.
    if not selected_channels:
        raise ValueError("selected_channels cannot be empty.")

    # A channel cannot appear twice in the evaluation set.
    if len(set(selected_channels)) != n_selected:
        raise ValueError("selected_channels cannot contain duplicates.")

    # CAR over selected channels requires at least two.
    if apply_car and n_selected < 2:
        raise ValueError("Selected-channel CAR needs at least two channels.")

    # Check all selected channels exist in the Epochs object.
    missing_channels = [
        channel
        for channel in selected_channels
        if channel not in held_out_epochs.ch_names
    ]

    # Report missing channels and stop evaluation.
    if missing_channels:
        raise ValueError(f"held_out_epochs lacks channels: {missing_channels}")

    # Copy Epochs and keep only the predetermined channels.
    selected_epochs = held_out_epochs.copy().pick(selected_channels)

    # If enabled, compute CAR using only current selected channels.
    if apply_car:
        selected_epochs.set_eeg_reference(
            "average",
            projection=False,
            verbose="ERROR",
        )

    # Convert selected Epochs to arrays and labels for model evaluation.
    X_selected, y, _ = epoch_to_array_func(selected_epochs)

    # Convert features explicitly to a NumPy array.
    X_selected = np.asarray(X_selected)

    # Convert labels to a NumPy array and flatten to 1D.
    y = np.asarray(y).reshape(-1)

    # Check trials-by-channels-by-time shape and agreement with labels
    # and selected channel count.
    if X_selected.ndim != 3 or X_selected.shape[:2] != (
        y.size, n_selected,
    ):
        raise ValueError(
            "Converted Epochs must be trials by channels by time "
            "and match labels and selected channel count."
        )

    # Check model input for NaN or infinity.
    if not np.isfinite(X_selected).all():
        raise ValueError("Selected-channel data contain NaN or Inf.")

    # Run repeated stratified CV on this fixed set.
    cv_summary, cv_raw = cv_evaluation_func(
        X=X_selected,
        y=y,
        estimator=estimator,
        n_splits=cv_n_splits,
        n_repeats=cv_n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # Create a separate transformer to avoid sharing fitted state.
    transformer = _new_transformer(feature_transformer)

    # Transform selected-channel data into a float NumPy array.
    log_power_features = np.asarray(
        transformer.fit_transform(X_selected),
        dtype=float,
    )

    # Expect one feature per trial and selected channel.
    if log_power_features.shape != (y.size, n_selected):
        raise ValueError(
            "Transformed features must be trials by selected channels."
        )

    # Check transformed features for NaN or infinity.
    if not np.isfinite(log_power_features).all():
        raise ValueError("LogPower features contain NaN or Inf.")

    redundancy_method = (str(redundancy_method).strip().lower())
    
    redundancy = calculate_redundancy_by_method(
        log_power_features,
        redundancy_method=redundancy_method,
        output="scalar",
    )

    # Redundancy must be finite to be valid.
    if not np.isfinite(redundancy):
        raise ValueError("Computed redundancy is not finite.")

    # Collect set details, redundancy, and CV metrics.
    result = {
        "n_trials": int(y.size),
        "n_channels": n_selected,
        "selected_channels": ";".join(selected_channels),
        "car_applied": bool(apply_car),
        "redundancy_method": redundancy_method,
        "redundancy": redundancy,
        **cv_summary,
    }

    # Return summary and raw per-fold CV results.
    return result, cv_raw


#%% 5. LOSO task cache and Top-K/Random-K evaluation

def build_analysis_signature(payload: dict) -> str:
    """Generate a SHA-256 signature for analysis settings and inputs.

    Serialize ``payload`` as compact JSON with sorted keys, then hash
    its UTF-8 bytes. Callers should include every result-affecting
    setting and input in the payload.

    Args:
        payload: Settings and inputs identifying this analysis.

    Returns:
        SHA-256 signature of 64 hexadecimal characters.
    """
    # Fix key order and separators to ignore irrelevant JSON formatting.
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )

    # Hash serialized content and return hexadecimal SHA-256.
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _load_valid_task(
    path: Path,
    *,
    analysis_signature: str,
    required_columns: set[str],
    overwrite_task_cache: bool,
) -> pd.DataFrame | None:
    """Load a task cache with required columns and matching signature.

    Return None when overwrite is requested, the file is missing or
    unreadable, data are empty, columns are missing, or signatures differ.

    Args:
        path: Task-cache CSV path.
        analysis_signature: Signature expected for the current analysis.
        required_columns: Required cache columns, including
            ``"analysis_signature"``.
        overwrite_task_cache: Whether to ignore cache and recompute.

    Returns:
        Valid cached DataFrame, or None if it cannot be reused.

    Raises:
        KeyError: If required_columns omits ``"analysis_signature"``
            and the loaded file lacks that column too.
    """
    # Skip old results when overwriting or the cache file is absent.
    if overwrite_task_cache or not path.is_file():
        return None

    # Treat damaged, malformed, or wrongly encoded files as unusable.
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return None

    # Empty caches or missing required columns cannot be reused.
    if frame.empty or required_columns - set(frame.columns):
        return None

    # Every row must share the expected analysis signature.
    signatures = frame["analysis_signature"].astype(str).unique()
    if len(signatures) != 1 or signatures[0] != analysis_signature:
        return None

    # Return the cache after all checks pass.
    return frame


def _decorate_cv_scores(
    cv_scores: pd.DataFrame,
    *,
    analysis_signature: str,
    held_out_subject: int,
    ica_type: str,
    timewin_name: str,
    bg_name: str,
    selection_method: str,
    selection_label: str,
    n_channels: int,
    redundancy_method: str,
    apply_car_after_selection: bool,
    random_iteration: int | None = None,
) -> pd.DataFrame:
    """Add analysis-task metadata columns to per-fold CV scores.

    Insert metadata at the start in dictionary order without modifying
    the original ``cv_scores``.

    Args:
        cv_scores: Per-fold CV results to decorate.
        analysis_signature: Current analysis signature.
        held_out_subject: Subject held out by outer LOSO.
        ica_type: ICA processing type.
        timewin_name: Time-window name.
        bg_name: Frequency-band name.
        selection_method: Electrode-selection method.
        selection_label: Electrode-set label.
        n_channels: Number of channels in this set.
        redundancy_method: Redundancy calculation method.
        apply_car_after_selection: Whether to reapply CAR after selection.
        random_iteration: Random-baseline iteration ID; None omits it.

    Returns:
        New DataFrame with task metadata before fold scores.

    Raises:
        ValueError: If cv_scores already has a metadata column to insert.
    """
    # Copy to avoid adding columns to the caller's DataFrame.
    result = cv_scores.copy()

    # Organize shared task details in the expected column order.
    metadata = {
        "analysis_signature": analysis_signature,
        "held_out_subject": int(held_out_subject),
        "subject_name": f"sub{int(held_out_subject):02d}",
        "ica_type": ica_type,
        "timewin_name": timewin_name,
        "BG_name": bg_name,
        "selection_method": selection_method,
        "selection_label": selection_label,
        "n_channels": int(n_channels),
        "redundancy_method": redundancy_method,
        "car_after_selection": bool(apply_car_after_selection),
    }

    # Only random-baseline tasks record a random iteration ID.
    if random_iteration is not None:
        metadata["random_iteration"] = int(random_iteration)

    # Insert metadata in order; scalar values fill each row.
    for position, (column, value) in enumerate(metadata.items()):
        result.insert(position, column, value)

    return result


def evaluate_selected_K_task(
    *,
    condition_cache_dir: Path,
    analysis_signature: str,
    held_out_epochs: Any,
    held_out_subject: int,
    selected_channels: Sequence[str],
    selection_label: str,
    training_group_scores: pd.Series,
    classifier_pipeline: Any,
    ica_type: str,
    timewin_name: str,
    bg_name: str,
    overwrite_task_cache: bool,
    apply_car_after_selection: bool,
    cv_n_splits: int,
    cv_n_repeats: int,
    random_state: int,
    n_jobs: int,
    redundancy_method: str,
) -> tuple[dict[str, Any], pd.DataFrame, bool]:
    """Evaluate or reuse a held-out subject's Top-K or All-channel task.

    Check summary and per-fold CV caches first. Reuse them if both exist
    and signatures, columns, and task IDs match. Otherwise evaluate the
    selected set and save new results.

    Args:
        condition_cache_dir: Task-cache root for this condition.
        analysis_signature: Signature of current settings and inputs.
        held_out_epochs: Epochs data for the held-out subject.
        held_out_subject: Held-out subject ID.
        selected_channels: Channel names in selection order.
        selection_label: Label for a Top-K or All-channel set.
        training_group_scores: Training-group channel scores used to
            read the last selected channel's score.
        classifier_pipeline: Classifier or Pipeline for CV.
        ica_type: ICA processing type.
        timewin_name: Time-window name.
        bg_name: Frequency-band name.
        overwrite_task_cache: Whether to ignore old task caches.
        apply_car_after_selection: Whether to reapply CAR after selection.
        cv_n_splits: Folds per repeated stratified CV.
        cv_n_repeats: Number of CV repeats.
        random_state: CV random seed.
        n_jobs: Parallel CV jobs.
        redundancy_method: Redundancy calculation method.

    Returns:
        Subject result dict, per-fold CV table, and cache-hit flag.
        True means cached results; False means recomputed and saved.
    """
    # Count selected channels and serialize their order for cache checks.
    n_selected = len(selected_channels)
    selected_channel_text = ";".join(selected_channels)

    # Name cache files by held-out subject and channel set.
    cache_stem = f"sub{held_out_subject:02d}_{selection_label}"
    summary_path = (
        condition_cache_dir / "selected" / f"{cache_stem}_summary.csv"
    )
    cv_path = condition_cache_dir / "selected" / f"{cache_stem}_cv.csv"

    # Load subject summary cache with matching signature and columns.
    cached_summary = _load_valid_task(
        summary_path,
        analysis_signature=analysis_signature,
        overwrite_task_cache=overwrite_task_cache,
        required_columns={
            "analysis_signature",
            "held_out_subject",
            "selection_label",
            "n_channels",
            "selected_channels",
            "bac_mean",
            "cohen_kappa_mean",
            "redundancy",
            "n_cv_scores",
        },
    )

    # Load fold CV cache separately; both must be valid for reuse.
    cached_cv = _load_valid_task(
        cv_path,
        analysis_signature=analysis_signature,
        overwrite_task_cache=overwrite_task_cache,
        required_columns={
            "analysis_signature",
            "held_out_subject",
            "selection_label",
            "n_channels",
            "balanced_accuracy",
            "cohen_kappa",
        },
    )

    # Confirm both caches passed file and signature checks.
    cache_is_valid = cached_summary is not None and cached_cv is not None

    if cache_is_valid:
        # Check one summary row, matching task and channels, and fold
        # row count matching the recorded CV score count.
        cache_is_valid = bool(
            len(cached_summary) == 1
            and int(cached_summary.iloc[0]["held_out_subject"])
            == held_out_subject
            and str(cached_summary.iloc[0]["selection_label"])
            == selection_label
            and int(cached_summary.iloc[0]["n_channels"]) == n_selected
            and str(cached_summary.iloc[0]["selected_channels"])
            == selected_channel_text
            and len(cached_cv)
            == int(cached_summary.iloc[0]["n_cv_scores"])
            and (cached_cv["held_out_subject"].astype(int) 
                 == held_out_subject).all()
            and (cached_cv["selection_label"].astype(str) 
                 == selection_label).all()
            and (cached_cv["n_channels"].astype(int) == n_selected).all()
        )

    # Return cached results when both files and task details match.
    if cache_is_valid:
        return cached_summary.iloc[0].to_dict(), cached_cv, True

    # Fully evaluate the fixed set when cache reuse fails.
    selected_result, cv_raw = evaluate_fixed_channel_set(
        held_out_epochs=held_out_epochs,
        selected_channels=selected_channels,
        estimator=classifier_pipeline,
        apply_car=apply_car_after_selection,
        cv_n_splits=cv_n_splits,
        cv_n_repeats=cv_n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
        redundancy_method=redundancy_method,
    )

    # Combine task IDs, selected channels, and subject metrics.
    subject_row = {
        "analysis_signature": analysis_signature,
        "held_out_subject": int(held_out_subject),
        "subject_name": f"sub{held_out_subject:02d}",
        "ica_type": ica_type,
        "timewin_name": timewin_name,
        "BG_name": bg_name,
        "selection_method": "loso_topk",
        "selection_label": selection_label,
        "n_channels": int(n_selected),
        "selected_channels": selected_channel_text,
        "car_after_selection": bool(apply_car_after_selection),

        # CAR reference uses every currently selected channel.
        "car_reference_n_channels": (
            int(n_selected) if apply_car_after_selection else 0
        ),

        # Record the last selected channel's original mean score.
        # Rounded median and SD may have resolved a tie at this boundary.
        "selection_threshold_score": float(
            training_group_scores.loc[selected_channels[-1]]
        ),

        # Add performance, redundancy, and other fixed-set results.
        **selected_result,
    }

    # Add signature, subject, condition, and set details to fold scores.
    decorated_cv = _decorate_cv_scores(
        cv_raw,
        analysis_signature=analysis_signature,
        redundancy_method=redundancy_method,
        apply_car_after_selection=apply_car_after_selection,
        held_out_subject=held_out_subject,
        ica_type=ica_type,
        timewin_name=timewin_name,
        bg_name=bg_name,
        selection_method="loso_topk",
        selection_label=selection_label,
        n_channels=n_selected,
    )

    # Save the one-row summary and per-fold CV table separately.
    _save_csv(pd.DataFrame([subject_row]), summary_path, atomic=True)
    _save_csv(decorated_cv, cv_path, atomic=True)

    # False indicates results were recomputed.
    return subject_row, decorated_cv, False


def evaluate_random_K_task(
    *,
    condition_cache_dir: Path,
    analysis_signature: str,
    held_out_epochs: Any,
    held_out_subject: int,
    selection_label: str,
    n_selected: int,
    common_channels: Sequence[str],
    training_channel_order: Sequence[str],
    classifier_pipeline: Any,
    expected_cv_rows: int,
    ica_type: str,
    timewin_name: str,
    bg_name: str,
    overwrite_task_cache: bool,
    apply_car_after_selection: bool,
    cv_n_splits: int,
    cv_n_repeats: int,
    random_state: int,
    n_jobs: int,
    redundancy_method: str,
    save_random_baseline_cv_scores: bool,
    random_baseline_n_iterations: int,
) -> tuple[pd.DataFrame, pd.DataFrame | None, int]:
    """Evaluate Random-K channel sets and reuse eligible iterations.

    Regenerate each channel set from a fixed seed and compare it with
    the cached set. Reuse eligible iterations, recompute others, then
    sort and save the full results by iteration number.

    Args:
        condition_cache_dir: Task-cache root for this condition.
        analysis_signature: Signature of current settings and inputs.
        held_out_epochs: Epochs for the held-out subject.
        held_out_subject: Held-out subject ID.
        selection_label: Label for this Random-K size.
        n_selected: Channels sampled per iteration.
        common_channels: Shared channels available for sampling.
        training_channel_order: Training-group order for sampled channels.
        classifier_pipeline: Classifier or Pipeline for CV.
        expected_cv_rows: Expected fold-CV records per iteration.
        ica_type: ICA processing type.
        timewin_name: Time-window name.
        bg_name: Frequency-band name.
        overwrite_task_cache: Whether to ignore old task caches.
        apply_car_after_selection: Whether to reapply CAR after selection.
        cv_n_splits: Folds per repeated stratified CV.
        cv_n_repeats: Number of CV repeats.
        random_state: Seed for channel sampling and CV.
        n_jobs: Parallel CV jobs.
        redundancy_method: Redundancy calculation method.
        save_random_baseline_cv_scores: Whether to save and reuse fold
            CV scores.
        random_baseline_n_iterations: Number of sampling iterations.

    Returns:
        All-iteration summary, optional fold-CV table, and number of
        iterations recomputed. The second item is None if not saved.

    Raises:
        RuntimeError: If sampled set size differs or restored iteration
            or fold-CV records are incomplete.
    """
    # Locate cache files by held-out subject and Random-K set.
    cache_stem = f"sub{held_out_subject:02d}_{selection_label}"
    summary_path = (
        condition_cache_dir / "random" / f"{cache_stem}_summary.csv"
    )
    cv_path = condition_cache_dir / "random" / f"{cache_stem}_cv.csv"

    # Load iteration summary cache and check signature and columns.
    cached_summary = _load_valid_task(
        summary_path,
        analysis_signature=analysis_signature,
        overwrite_task_cache=overwrite_task_cache,
        required_columns={
            "analysis_signature",
            "held_out_subject",
            "selection_label",
            "n_channels",
            "random_iteration",
            "selected_channels",
            "bac_mean",
            "cohen_kappa_mean",
            "redundancy",
        },
    )

    # Read fold-CV cache only when fold scores should be saved.
    cached_cv = None
    if save_random_baseline_cv_scores:
        cached_cv = _load_valid_task(
            cv_path,
            analysis_signature=analysis_signature,
            overwrite_task_cache=overwrite_task_cache,
            required_columns={
                "analysis_signature",
                "held_out_subject",
                "selection_label",
                "n_channels",
                "random_iteration",
                "balanced_accuracy",
                "cohen_kappa",
            },
        )

    # Index usable summary rows by random iteration.
    summary_by_iteration: dict[int, pd.Series] = {}

    if cached_summary is not None:
        # Check that all rows belong to this task and IDs are unique.
        static_valid = bool(
            (cached_summary["held_out_subject"].astype(int)
             == held_out_subject).all()
            and (cached_summary["selection_label"].astype(str)
                 == selection_label).all()
            and (cached_summary["n_channels"].astype(int)
                 == n_selected).all()
            and not cached_summary["random_iteration"].duplicated().any()
        )

        # Index iterations only after all task details match.
        if static_valid:
            summary_by_iteration = {
                int(row["random_iteration"]): row
                for _, row in cached_summary.iterrows()
            }

    # Track iterations with the expected number of CV rows.
    valid_cv_iterations: set[int] = set()

    if save_random_baseline_cv_scores and cached_cv is not None:
        # Check that all fold-cache rows belong to this task.
        static_cv_valid = bool(
            (cached_cv["held_out_subject"].astype(int)
             == held_out_subject).all()
            and (cached_cv["selection_label"].astype(str)
                 == selection_label).all()
            and (cached_cv["n_channels"].astype(int)
                 == n_selected).all()
        )

        if static_cv_valid:
            # Reuse only iterations with the expected fold row count.
            cv_counts = cached_cv.groupby("random_iteration").size()
            valid_cv_iterations = set(
                cv_counts.loc[cv_counts == expected_cv_rows]
                .index.astype(int)
                .tolist()
            )

    # Seed the sampler with fixed inputs. Even cache hits draw a sample
    # so later iterations retain the same random channel sets.
    subset_rng = np.random.default_rng(
        np.random.SeedSequence(
            [int(random_state), held_out_subject, int(n_selected)]
        )
    )

    # Collect final summary rows and optional fold-CV tables.
    final_rows: list[dict[str, Any]] = []
    final_cv_frames: list[pd.DataFrame] = []
    n_recomputed = 0

    # Iteration IDs start at 1.
    for random_iteration in range(1, random_baseline_n_iterations + 1):
        # Sample a fixed number of shared channels without replacement.
        sampled_indices = subset_rng.choice(
            len(common_channels),
            size=n_selected,
            replace=False,
        )
        sampled_set = {common_channels[index] for index in sampled_indices}

        # Order sampled channels by training-group channel order.
        random_channels = [
            channel
            for channel in training_channel_order
            if channel in sampled_set
        ]

        # Sampled and ordered set sizes must agree.
        if len(random_channels) != n_selected:
            raise RuntimeError("Random channel set has the wrong size.")

        # Serialize this channel set for cache storage.
        random_channel_text = ";".join(random_channels)

        # Find a cached summary for the same iteration.
        cached_row = summary_by_iteration.get(random_iteration)

        # Cached channels must match this regenerated set. If saving
        # fold scores, the iteration also needs a complete CV cache.
        can_reuse = bool(
            cached_row is not None
            and str(cached_row["selected_channels"]) == random_channel_text
            and (
                not save_random_baseline_cv_scores
                or random_iteration in valid_cv_iterations
            )
        )

        if can_reuse:
            # Include a cached summary row in final results.
            final_rows.append(cached_row.to_dict())

            # Include this iteration's cached fold scores if enabled.
            if save_random_baseline_cv_scores and cached_cv is not None:
                final_cv_frames.append(
                    cached_cv.loc[
                        cached_cv["random_iteration"].astype(int)
                        == random_iteration
                    ].copy()
                )
            continue

        # Evaluate the sampled fixed set when this iteration is not reusable.
        random_result, random_cv_raw = evaluate_fixed_channel_set(
            held_out_epochs=held_out_epochs,
            selected_channels=random_channels,
            estimator=classifier_pipeline,
            apply_car=apply_car_after_selection,
            cv_n_splits=cv_n_splits,
            cv_n_repeats=cv_n_repeats,
            random_state=random_state,
            n_jobs=n_jobs,
            redundancy_method=redundancy_method,
        )

        # Combine task, sampling, and evaluation details.
        random_row = {
            "analysis_signature": analysis_signature,
            "held_out_subject": int(held_out_subject),
            "subject_name": f"sub{held_out_subject:02d}",
            "ica_type": ica_type,
            "timewin_name": timewin_name,
            "BG_name": bg_name,
            "selection_method": "random_k",
            "selection_label": selection_label,
            "n_channels": int(n_selected),
            "random_iteration": int(random_iteration),
            "selected_channels": random_channel_text,
            "car_after_selection": bool(apply_car_after_selection),
            "car_reference_n_channels": (
                int(n_selected) if apply_car_after_selection else 0
            ),
            **random_result,
        }

        # Add the new result and increment the recomputation count.
        final_rows.append(random_row)
        n_recomputed += 1

        if save_random_baseline_cv_scores:
            # Decorate new fold scores with task and iteration details.
            final_cv_frames.append(
                _decorate_cv_scores(
                    random_cv_raw,
                    analysis_signature=analysis_signature,
                    redundancy_method=redundancy_method,
                    apply_car_after_selection=apply_car_after_selection,
                    held_out_subject=held_out_subject,
                    ica_type=ica_type,
                    timewin_name=timewin_name,
                    bg_name=bg_name,
                    selection_method="random_k",
                    selection_label=selection_label,
                    n_channels=n_selected,
                    random_iteration=random_iteration,
                )
            )

    # Merge cached and new summaries in iteration order.
    random_frame = (
        pd.DataFrame(final_rows)
        .sort_values("random_iteration")
        .reset_index(drop=True)
    )

    # Verify coverage of every requested iteration ID.
    expected_iterations = np.arange(1, random_baseline_n_iterations + 1)
    if not np.array_equal(
        random_frame["random_iteration"].to_numpy(int),
        expected_iterations,
    ):
        raise RuntimeError("Random-K iteration sequence is incomplete.")

    # Save the complete iteration summary.
    _save_csv(random_frame, summary_path, atomic=True)

    # Leave fold results as None when score saving is disabled.
    random_cv_frame = None

    if save_random_baseline_cv_scores:

        random_cv_frame = pd.concat(final_cv_frames, ignore_index=True)

        # Each iteration should contain expected_cv_rows fold rows.
        expected_total_cv_rows = (
            random_baseline_n_iterations * expected_cv_rows
        )
        if len(random_cv_frame) != expected_total_cv_rows:
            raise RuntimeError("Random-K fold-CV cache is incomplete.")

        # Save the complete fold-CV table.
        _save_csv(random_cv_frame, cv_path, atomic=True)

    return random_frame, random_cv_frame, n_recomputed


#%% 6. Metric changes relative to the All-channel baseline

def add_all_channel_deltas(
    subject_results: pd.DataFrame,
    *,
    key_columns: Sequence[str],
    selection_column: str = "selection_label",
    baseline_label: str = "all",
) -> pd.DataFrame:
    """Compute metric differences from the All-channel baseline.

    For each task identified by ``key_columns``, find its baseline row
    and subtract baseline metrics from each current row:

    - ``bac_delta_vs_all = bac_mean - bac_all``
    - ``cohen_kappa_delta_vs_all = cohen_kappa_mean - cohen_kappa_all``
    - ``redundancy_delta_vs_all = redundancy - redundancy_all``

    Positive BAC or kappa deltas exceed baseline; negative redundancy
    deltas fall below baseline.

    Args:
        subject_results: Results by test task and channel set.
        key_columns: Columns identifying a task, such as condition and
            held-out subject.
        selection_column: Channel-set label column; defaults to
            ``"selection_label"``.
        baseline_label: All-channel label; defaults to ``"all"``.

    Returns:
        DataFrame with baseline metrics and ``*_delta_vs_all`` columns.

    Raises:
        ValueError: If columns are missing or a task has zero or multiple
            All-channel baselines.
    """
    # Collect task IDs, set label, and metrics needed for differences.
    required_columns = (
        set(key_columns)
        | {
            selection_column,
            "bac_mean",
            "cohen_kappa_mean",
            "redundancy",
        }
    )

    # Check required columns before finding baselines.
    missing = required_columns - set(subject_results.columns)
    if missing:
        raise ValueError(f"subject_results lacks columns: {sorted(missing)}")

    # Select All-channel baseline rows and their three metrics.
    baseline = subject_results.loc[
        subject_results[selection_column] == baseline_label,
        list(key_columns)
        + ["bac_mean", "cohen_kappa_mean", "redundancy"],
    ].copy()

    # Each test task must have one All-channel baseline row.
    duplicated = baseline.duplicated(list(key_columns), keep=False,)
    
    if duplicated.any():
        raise ValueError("A test task has multiple All-channel baselines.")

    # Count all tasks and those with a baseline.
    expected_keys = subject_results[list(key_columns)].drop_duplicates()
    baseline_keys = baseline[list(key_columns)].drop_duplicates()

    # Fewer baseline keys means some tasks lack a baseline.
    if len(expected_keys) != len(baseline_keys):
        raise ValueError("Some test tasks lack an All-channel baseline.")

    # Rename baseline metrics to distinguish them from current metrics.
    baseline = baseline.rename(
        columns={
            "bac_mean": "bac_all",
            "cohen_kappa_mean": "cohen_kappa_all",
            "redundancy": "redundancy_all",
        }
    )

    # Merge one baseline into all sets for each task. many_to_one
    # requires unique task keys in the baseline table.
    merged = subject_results.merge(
        baseline,
        on=list(key_columns),
        how="left",
        validate="many_to_one",
    )

    # Positive BAC delta exceeds the All-channel baseline.
    merged["bac_delta_vs_all"] = (
        merged["bac_mean"] - merged["bac_all"]
    )

    # Positive kappa delta exceeds the All-channel baseline.
    merged["cohen_kappa_delta_vs_all"] = (
        merged["cohen_kappa_mean"] - merged["cohen_kappa_all"]
    )

    # Negative redundancy delta falls below the All-channel baseline.
    merged["redundancy_delta_vs_all"] = (
        merged["redundancy"] - merged["redundancy_all"]
    )

    return merged


#%% 7. Random baseline and group randomization tests

def match_group(
    dataframe: pd.DataFrame,
    key_dict: dict[str, Any],
) -> pd.DataFrame:
    """Filter rows by column values, matching missing keys too.

    Compare ordinary values for equality; a missing key matches missing
    values in that column. Combine multiple conditions with logical AND.

    Args:
        dataframe: Table to filter.
        key_dict: Column-to-target mapping with scalar values.

    Returns:
        Rows satisfying all keys; an empty dict returns all rows.

    Raises:
        KeyError: If a key_dict column is absent from the table.
    """
    # Start with all rows and apply each column condition.
    mask = np.ones(len(dataframe), dtype=bool)

    for column, value in key_dict.items():
        # Get the column for this group key.
        series = dataframe[column]

        # Match missing keys with isna(); compare ordinary keys directly.
        mask &= (
            series.isna().to_numpy()
            if pd.isna(value) else series.eq(value).to_numpy()
        )

    # Keep rows satisfying all group keys.
    return dataframe.loc[mask]


def _validate_randomization_tables(
    selected_results: pd.DataFrame,
    random_results: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    subject_column: str,
    random_iteration_column: str,
    selection_column: str,
    bac_column: str,
    kappa_column: str,
    redundancy_column: str,
) -> None:
    """Validate basic structure of selected and random-baseline tables.

    Check required columns, nonempty tables, and unique record keys.
    This checks structure only, not task-key correspondence across tables.

    Args:
        selected_results: Subject-level selected-set results.
        random_results: Subject-level random-iteration results.
        group_columns: Columns identifying an experiment group.
        subject_column: Subject ID column.
        random_iteration_column: Random iteration ID column.
        selection_column: Channel-selection label column.
        bac_column: Balanced-accuracy column.
        kappa_column: Cohen's kappa column.
        redundancy_column: Redundancy column.

    Raises:
        ValueError: If a table lacks columns, is empty, or has duplicate
            subject-level keys.
    """
    # Selected results need group, subject, selection, and three metrics.
    required_selected = {
        *group_columns,
        subject_column,
        selection_column,
        bac_column,
        kappa_column,
        redundancy_column,
    }

    # Random results use iteration IDs to distinguish samples.
    required_random = {
        *group_columns,
        subject_column,
        random_iteration_column,
        bac_column,
        kappa_column,
        redundancy_column,
    }

    # Find missing columns in each table.
    missing_selected = required_selected - set(selected_results.columns)
    missing_random = required_random - set(random_results.columns)

    if missing_selected:
        raise ValueError(
            f"selected_results lacks columns: {sorted(missing_selected)}"
        )

    if missing_random:
        raise ValueError(
            f"random_results lacks columns: {sorted(missing_random)}"
        )

    # Both tables need at least one row for later summaries.
    if selected_results.empty or random_results.empty:
        raise ValueError(
            "selected_results and random_results cannot be empty."
        )

    # Group and subject uniquely identify a selected result.
    selected_keys = [*group_columns, subject_column]

    # Random results also need iteration ID to distinguish rows.
    random_keys = [
        *group_columns,
        random_iteration_column,
        subject_column,
    ]

    # No duplicate selected results for a group and subject.
    if selected_results.duplicated(selected_keys).any():
        raise ValueError(
            "selected_results has duplicate subject-level rows."
        )

    # No duplicate random rows for a group, iteration, and subject.
    if random_results.duplicated(random_keys).any():
        raise ValueError(
            "random_results has duplicate iteration-subject rows."
        )


def _summarize_random_metric(
    selected_value: float,
    random_values: np.ndarray,
    *,
    q_low: float,
    q_high: float,
    higher_is_better: bool,
) -> tuple[float, float, float, float, float, float, float]:
    """Summarize random baselines and compare the selected result.

    Compute random mean, sample SD, median, and selected quantiles.
    A positive effect favors selection over the random mean. The
    one-sided empirical p-value uses a plus-one correction.
    [1] B. Phipson and G. K. Smyth,
        "Permutation P-values should never be zero: calculating exact
        P-values when permutations are randomly drawn,"
        Stat Appl Genet Mol Biol, vol. 9, p. Article39, 2010,
        doi: 10.2202/1544-6115.1585.

    Args:
        selected_value: Metric value for the selected set.
        random_values: Nonempty array of random-iteration metrics.
        q_low: Lower quantile probability in [0, 1].
        q_high: Upper quantile probability in [0, 1].
        higher_is_better: Whether larger metric values are better.

    Returns:
        Random mean, sample SD, median, lower and upper quantiles,
        effect, and one-sided empirical p-value.
    """
    # Summarize center and spread of randomized metrics.
    random_mean = float(random_values.mean())
    random_std = _sample_std(random_values)
    random_median = float(np.median(random_values))

    # Compute lower and upper random-distribution quantiles.
    random_q_low = float(np.quantile(random_values, q_low))
    random_q_high = float(np.quantile(random_values, q_high))

    if higher_is_better:
        # Positive effect means selected exceeds random mean.
        effect = float(selected_value - random_mean)

        # Right-tail p-value counts random values at or above selected.
        empirical_p = float(
            (1 + np.count_nonzero(random_values >= selected_value))
            / (random_values.size + 1)
        )
    else:
        # Positive effect means selected falls below random mean.
        effect = float(random_mean - selected_value)

        # Left-tail p-value counts random values at or below selected.
        empirical_p = float(
            (1 + np.count_nonzero(random_values <= selected_value))
            / (random_values.size + 1)
        )

    return (
        random_mean,
        random_std,
        random_median,
        random_q_low,
        random_q_high,
        effect,
        empirical_p,
    )


def _random_metric_fields(
    metric: str,
    selected_value: float,
    random_values: np.ndarray,
    *,
    q_low: float,
    q_high: float,
    p_threshold: float,
    scope: Literal["subject", "group"],
) -> dict[str, float | bool]:
    """Build subject- or group-level randomization fields for one metric.

    Summarize random distribution, quantiles, effect, and one-sided
    p-value, then name fields by ``scope``. Lower redundancy is better;
    higher values are better for other metrics.

    Args:
        metric: Metric name, such as bac, cohen_kappa, or redundancy.
        selected_value: Selected-set metric; at group level, use the
            selected-K mean across subjects.
        random_values: Metrics by random iteration; at group level,
            each is that iteration's mean across subjects.
        q_low: Lower random-distribution quantile probability.
        q_high: Upper random-distribution quantile probability.
        p_threshold: One-sided empirical p-value threshold.
        scope: ``"subject"`` or ``"group"`` result level.

    Returns:
        Fields for selected value, random summaries and quantiles, effect,
        p-value, threshold, and significance. Quantiles use q_low/q_high.

    Raises:
        ValueError: If scope is neither subject nor group.
    """
    # Summarize the random distribution; only redundancy favors lower.
    (
        random_mean,
        random_std,
        random_median,
        random_q_low,
        random_q_high,
        effect,
        empirical_p,
    ) = _summarize_random_metric(
        selected_value=selected_value,
        random_values=random_values,
        q_low=q_low,
        q_high=q_high,
        higher_is_better=(metric != "redundancy"),
    )

    if scope == "subject":
        # Subject-level fields omit a group prefix.
        selected_name = f"selected_{metric}"
        random_prefix = f"random_{metric}"

        # Effect field names reflect the metric's favorable direction.
        effect_name = (
            f"{metric}_effect_random_minus_selected"
            if metric == "redundancy"
            else f"{metric}_effect_selected_minus_random"
        )
        p_name = f"{metric}_empirical_p_one_sided"

    elif scope == "group":
        # Group selected and random values are means across subjects.
        selected_name = f"selected_group_{metric}_mean"
        random_prefix = f"random_group_{metric}"

        # Group effects and empirical p-values use group field names.
        effect_name = (
            f"{metric}_group_effect_random_minus_selected"
            if metric == "redundancy"
            else f"{metric}_group_effect_selected_minus_random"
        )
        p_name = f"{metric}_group_empirical_p_one_sided"

    else:
        raise ValueError(f"Unsupported randomization scope: {scope}")

    # Mark significant only when p is strictly below the threshold.
    return {
        selected_name: selected_value,
        f"{random_prefix}_mean": random_mean,
        f"{random_prefix}_std": random_std,
        f"{random_prefix}_median": random_median,
        f"{random_prefix}_q_low": random_q_low,
        f"{random_prefix}_q_high": random_q_high,
        effect_name: effect,
        p_name: empirical_p,
        f"{metric}_p_threshold": p_threshold,
        f"{metric}_significant": bool(empirical_p < p_threshold),
    }


def summarize_subject_random_baseline(
    selected_results: pd.DataFrame,
    random_results: pd.DataFrame,
    *,
    confidence_level: float = 0.95,
    p_threshold: float = 0.05,
    group_columns: Sequence[str] = (
        "ica_type",
        "timewin_name",
        "BG_name",
        "selection_label",
        "n_channels",
    ),
    subject_column: str = "held_out_subject",
    random_iteration_column: str = "random_iteration",
    selection_column: str = "selection_label",
    all_channels_label: str = "all",
    bac_column: str = "bac_mean",
    kappa_column: str = "cohen_kappa_mean",
    redundancy_column: str = "redundancy",
) -> pd.DataFrame:
    """Compare each held-out subject's Top-K result with Random-K.

    For each non-All selected result, find Random-K iterations with the
    same condition, channel count, and subject. Summarize random BAC,
    kappa, and redundancy with effects and one-sided empirical p-values.

    Higher BAC and kappa and lower redundancy are better. Positive
    effects favor the selected result. Empirical p-values use a plus-one
    correction and count random values equal to the selected value.

    Mark subject-level significance by p_threshold without across-K FDR.

    Args:
        selected_results: Selected-channel results by held-out subject.
        random_results: Random-K results by subject and iteration.
        confidence_level: Central random-quantile coverage, strictly
            between 0 and 1; defaults to 0.95.
        p_threshold: One-sided empirical p threshold, strictly between
            0 and 1; defaults to 0.05.
        group_columns: Columns identifying condition and channel set.
        subject_column: Held-out subject ID column.
        random_iteration_column: Random iteration ID column.
        selection_column: Channel-set label column.
        all_channels_label: All-channel label, excluded from comparison.
        bac_column: Balanced-accuracy column.
        kappa_column: Cohen's kappa column.
        redundancy_column: Redundancy column.

    Returns:
        One row per compared subject-level Top-K result, with selected
        values, random summaries, effects, p-values, and significance.
        q_low and q_high fields hold random-distribution quantiles.

    Raises:
        ValueError: If parameters or tables are invalid, a random
            baseline is absent, or metrics contain NaN or Inf.
    """
    # Central quantile coverage must lie strictly between 0 and 1.
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1.")

    # Empirical p threshold must lie strictly between 0 and 1.
    if not 0.0 < p_threshold < 1.0:
        raise ValueError("p_threshold must be between 0 and 1.")

    # Convert group columns to a list for checks, matching, and output.
    group_columns = list(group_columns)

    # Check required fields, nonempty tables, and unique keys.
    _validate_randomization_tables(
        selected_results,
        random_results,
        group_columns=group_columns,
        subject_column=subject_column,
        random_iteration_column=random_iteration_column,
        selection_column=selection_column,
        bac_column=bac_column,
        kappa_column=kappa_column,
        redundancy_column=redundancy_column,
    )

    # Exclude All-channel results from Top-K versus Random-K comparison.
    selected_topk = selected_results.loc[
        selected_results[selection_column] != all_channels_label
    ]

    # Convert central coverage to tail quantiles; 0.95 gives 0.025 and
    # 0.975.
    alpha = 1.0 - confidence_level
    q_low = alpha / 2.0
    q_high = 1.0 - alpha / 2.0

    # Produce one summary row per compared subject-level selection.
    rows: list[dict[str, Any]] = []

    for _, selected_row in selected_topk.iterrows():
        # Identify the comparison task by group and subject.
        key_dict = {
            column: selected_row[column]
            for column in group_columns
        }
        key_dict[subject_column] = selected_row[subject_column]

        # Find all Random-K iterations for this subject and condition.
        random_group = match_group(random_results, key_dict,)

        if random_group.empty:
            raise ValueError(f"Random baseline results missing: {key_dict}")

        # Read all iteration values for the three metrics.
        bac_random = random_group[bac_column].to_numpy(dtype=float)
        kappa_random = random_group[kappa_column].to_numpy(dtype=float)
        redundancy_random = random_group[
            redundancy_column
        ].to_numpy(dtype=float)

        # Read metric values for the current Top-K set.
        selected_bac = float(selected_row[bac_column])
        selected_kappa = float(selected_row[kappa_column])
        selected_redundancy = float(selected_row[redundancy_column])

        # All selected and random values must be finite.
        if not np.isfinite(
            np.r_[
                selected_bac,
                selected_kappa,
                selected_redundancy,
                bac_random,
                kappa_random,
                redundancy_random,
            ]
        ).all():
            raise ValueError(f"Randomization metrics contain NaN or Inf: "
                             f"{key_dict}")

        # Use the same statistics and CSV field order for all metrics.
        n_random = int(bac_random.size)
        if kappa_random.size != n_random or redundancy_random.size != n_random:
            raise ValueError(
                "BAC, Cohen's kappa, and redundancy have different "
                "random iteration counts."
            )

        row = {**key_dict, "n_random_iterations": n_random}
        for metric, selected_value, random_values in (
            ("bac", selected_bac, bac_random),
            ("cohen_kappa", selected_kappa, kappa_random),
            ("redundancy", selected_redundancy, redundancy_random),
        ):
            row.update(_random_metric_fields(
                metric, selected_value, random_values,
                q_low=q_low, q_high=q_high,
                p_threshold=p_threshold, scope="subject",
            ))
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_group_randomization_test(
    selected_results: pd.DataFrame,
    random_results: pd.DataFrame,
    *,
    confidence_level: float = 0.95,
    p_threshold: float = 0.05,
    group_columns: Sequence[str] | None = None,
    subject_column: str = "held_out_subject",
    random_iteration_column: str = "random_iteration",
    selection_column: str = "selection_label",
    all_channels_label: str = "all",
    bac_column: str = "bac_mean",
    kappa_column: str = "cohen_kappa_mean",
    redundancy_column: str = "redundancy",
    sort_columns: Sequence[str] | None = ("n_channels",),
) -> pd.DataFrame:
    """Compare selected-K and Random-K group-level metric means.

    For each condition and K, average selected-K over held-out subjects.
    Average each Random-K iteration over the same subjects to form a
    random distribution of group means.

    Higher BAC and kappa and lower redundancy are better. One-sided
    empirical p-values count random group means at least as favorable
    as selected-K. Positive effects favor selected-K over random mean.

    This calculates raw empirical p-values and threshold decisions;
    a later step applies across-K BH-FDR correction.

    Args:
        selected_results: Selected-K results by held-out subject.
        random_results: Random-K results by subject and iteration.
        confidence_level: Central coverage of random group means,
            strictly between 0 and 1; defaults to 0.95.
        p_threshold: Raw one-sided empirical p threshold, strictly
            between 0 and 1; defaults to 0.05.
        group_columns: Condition and K columns; None uses defaults.
        subject_column: Held-out subject ID column.
        random_iteration_column: Random iteration ID column.
        selection_column: Channel-set label column.
        all_channels_label: All-channel label, excluded from tests.
        bac_column: Balanced-accuracy column.
        kappa_column: Cohen's kappa column.
        redundancy_column: Redundancy column.
        sort_columns: Output sort columns; None leaves row order intact.

    Returns:
        One row per condition and K with selected-K group mean, random
        group-mean summaries, effects, p-values, and raw decisions.
        q_low and q_high fields hold random group-mean quantiles.

    Raises:
        ValueError: If parameters or tables are invalid, no selected-K
            results can be tested, random baselines or subjects mismatch,
            or metrics contain NaN or Inf.
    """
    # Central quantile coverage must lie strictly between 0 and 1.
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1.")

    # Raw empirical p threshold must lie strictly between 0 and 1.
    if not 0.0 < p_threshold < 1.0:
        raise ValueError("p_threshold must be between 0 and 1.")

    # Use condition, set label, and channel count as default grouping.
    if group_columns is None:
        group_columns = (
            "ica_type",
            "timewin_name",
            "BG_name",
            "selection_label",
            "n_channels",
        )

    # Preserve column order and require at least one grouping field.
    group_columns = list(group_columns)
    if not group_columns:
        raise ValueError("group_columns cannot be empty.")

    # Check required fields, nonempty tables, and unique keys.
    _validate_randomization_tables(
        selected_results,
        random_results,
        group_columns=group_columns,
        subject_column=subject_column,
        random_iteration_column=random_iteration_column,
        selection_column=selection_column,
        bac_column=bac_column,
        kappa_column=kappa_column,
        redundancy_column=redundancy_column,
    )

    # Exclude All-channel sets from selected-K versus Random-K tests.
    selected_topk = selected_results.loc[
        selected_results[selection_column] != all_channels_label
    ]
    if selected_topk.empty:
        raise ValueError("No Top-K results are available for testing.")

    # Convert central coverage to tail quantiles; 0.95 gives 0.025
    # and 0.975.
    alpha = 1.0 - confidence_level
    q_low = alpha / 2.0
    q_high = 1.0 - alpha / 2.0

    # Produce one group result per condition and K.
    rows: list[dict[str, Any]] = []

    for key, selected_group in selected_topk.groupby(
        group_columns,
        sort=False,
        dropna=False,
    ):
        # Wrap a single grouping key in a tuple.
        if not isinstance(key, tuple):
            key = (key,)

        # Map group keys to columns for matching and output.
        key_dict = dict(zip(group_columns, key, strict=True))

        # Find Random-K records for the same condition and K.
        random_group = match_group(random_results, key_dict)
        if random_group.empty:
            raise ValueError(f"Missing random baseline results: {key_dict}")

        # Get held-out subjects covered by selected-K.
        expected_subjects = set(selected_group[subject_column])

        # Collect subjects covered by each random iteration.
        iteration_subjects = (
            random_group
            .groupby(random_iteration_column, dropna=False,)[subject_column]
            .agg(set)
        )

        # Each random iteration must cover exactly those subjects.
        bad_iterations = iteration_subjects.loc[
            iteration_subjects.map(
                lambda subjects: subjects != expected_subjects
            )
        ]
        if not bad_iterations.empty:
            raise ValueError(
                "Some random iterations do not cover the same subjects "
                f"as Top-K: {key_dict}"
            )

        # Compute selected-K group means across subjects.
        selected_bac = float(selected_group[bac_column].mean())
        selected_kappa = float(selected_group[kappa_column].mean())
        selected_redundancy = float(
            selected_group[redundancy_column].mean()
        )

        # Each Random-K iteration contributes one across-subject mean.
        # These means form the random distribution for comparison.
        random_iteration_means = (
            random_group
            .groupby(random_iteration_column, sort=True, dropna=False,)
            .agg(
                group_random_bac=(bac_column, "mean"),
                group_random_cohen_kappa=(kappa_column, "mean"),
                group_random_redundancy=(redundancy_column, "mean"),
            )
        )

        # Extract per-iteration group means for all three metrics.
        random_bac = (
            random_iteration_means["group_random_bac"]
            .to_numpy(dtype=float)
        )
        random_kappa = (
            random_iteration_means["group_random_cohen_kappa"]
            .to_numpy(dtype=float)
        )
        random_redundancy = (
            random_iteration_means["group_random_redundancy"]
            .to_numpy(dtype=float)
        )

        # All selected-K and Random-K group means must be finite.
        if not np.isfinite(
            np.r_[
                selected_bac,
                selected_kappa,
                selected_redundancy,
                random_bac,
                random_kappa,
                random_redundancy,
            ]
        ).all():
            raise ValueError(f"Randomization statistics contain NaN or Inf: {key_dict}")

        # Use the same statistics and existing group fields for each metric.
        row = {
            **key_dict,
            "n_subjects": len(expected_subjects),
            "n_random_iterations": int(random_bac.size),
        }
        for metric, selected_value, random_values in (
            ("bac", selected_bac, random_bac),
            ("cohen_kappa", selected_kappa, random_kappa),
            ("redundancy", selected_redundancy, random_redundancy),
        ):
            row.update(_random_metric_fields(
                metric, selected_value, random_values,
                q_low=q_low, q_high=q_high,
                p_threshold=p_threshold, scope="group",
            ))
        rows.append(row)

    # Combine group results across conditions.
    result = pd.DataFrame(rows)

    if sort_columns is not None:
        # Check requested sort columns exist.
        sort_columns = list(sort_columns)
        missing = set(sort_columns) - set(result.columns)
        if missing:
            raise ValueError(f"Output lacks sort columns: {sorted(missing)}")

        # Stable sort preserves original order for equal sort values.
        result = result.sort_values(sort_columns, kind="mergesort",)

    return result.reset_index(drop=True)


#%% 8. BH-FDR correction across K

def _benjamini_hochberg_adjust(
    p_values: Sequence[float],
) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR correction to a set of p-values.

    Sort the p-values, adjust them by rank, enforce monotonicity with
    a reverse cumulative minimum, then restore their original order.

    Args:
        p_values: Sequence of p-values, each within ``[0, 1]``.

    Returns:
        One-dimensional array of adjusted p-values in input order.

    Raises:
        ValueError: Input is empty, nonfinite, or outside ``[0, 1]``.
    """
    # Convert to a one-dimensional float array for validation.
    p_values = np.asarray(p_values, dtype=float,).reshape(-1)

    # At least one p-value is required.
    if p_values.size == 0:
        raise ValueError("BH-FDR requires at least one p-value.")

    # NaN and Inf cannot be sorted or adjusted.
    if not np.isfinite(p_values).all():
        raise ValueError("BH-FDR input contains NaN or Inf.")

    # P-values must lie in the closed interval [0, 1].
    if np.any((p_values < 0.0) | (p_values > 1.0)):
        raise ValueError("P-values must lie within [0, 1].")

    # Count the tests in this FDR family.
    n_tests = p_values.size

    # Sort p-values in ascending order with a stable index.
    order = np.argsort(p_values, kind="mergesort")
    sorted_p = p_values[order]

    # BH ranks start at 1.
    ranks = np.arange(1, n_tests + 1, dtype=float)

    # Compute initial adjusted values as p_(i) * n_tests / rank.
    sorted_q = sorted_p * float(n_tests) / ranks

    # Take the reverse cumulative minimum to enforce monotonicity.
    sorted_q = np.minimum.accumulate(sorted_q[::-1])[::-1]

    # Clip adjusted values to the valid range.
    sorted_q = np.clip(sorted_q, 0.0, 1.0)

    # Restore adjusted values to their original positions.
    q_values = np.empty_like(sorted_q)
    q_values[order] = sorted_q

    return q_values


def add_across_k_fdr_correction(
    group_randomization_results: pd.DataFrame,
    *,
    alpha: float = 0.05,
    family_columns: Sequence[str] = (
        "ica_type",
        "timewin_name",
        "BG_name",
    ),
    selection_column: str = "selection_label",
    all_channels_label: str = "all",
    bac_p_column: str = "bac_group_empirical_p_one_sided",
    kappa_p_column: str = "cohen_kappa_group_empirical_p_one_sided",
    redundancy_p_column: str = "redundancy_group_empirical_p_one_sided",
) -> pd.DataFrame:
    """Apply BH-FDR correction across K within each condition.

    For each condition defined by ``family_columns``, collect p-values
    from all non-``all`` rows. Adjust BAC, Cohen's kappa, and redundancy
    as separate families. All-electrode rows retain NaN adjusted values
    and ``False`` rejection flags.

    Args:
        group_randomization_results: Group test results by condition
            and K.
        alpha: Significance threshold after BH correction, strictly
            between 0 and 1. Defaults to 0.05.
        family_columns: Columns defining an FDR test family.
        selection_column: Electrode-set label column.
        all_channels_label: Label for the all-electrode set.
        bac_p_column: Column with one-sided empirical BAC p-values.
        kappa_p_column: Column with one-sided empirical kappa p-values.
        redundancy_p_column: Column with one-sided empirical redundancy
            p-values.

    Returns:
        Copy of the input with ``*_fdr_q`` and ``*_fdr_reject`` columns
        for each metric. A rejection flag is ``True`` when its adjusted
        p-value is at most ``alpha``.

    Raises:
        ValueError: Invalid ``alpha`` or p-values, missing columns, or
            no reduced-electrode rows.
    """
    # Require a significance threshold strictly between 0 and 1.
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    # Add results to a copy, leaving the input unchanged.
    result = group_randomization_results.copy()

    # Gather grouping, selection, and metric p-value columns.
    required_columns = {
        *family_columns,
        selection_column,
        bac_p_column,
        kappa_p_column,
        redundancy_p_column,
    }

    # Validate required columns before grouping.
    missing = required_columns - set(result.columns)
    if missing:
        raise ValueError(
            "FDR input is missing required columns: "
            f"{sorted(missing)}"
        )

    # Each metric forms a separate BH-FDR test family.
    metric_p_columns = (
        ("bac", bac_p_column),
        ("cohen_kappa", kappa_p_column),
        ("redundancy", redundancy_p_column),
    )
    for metric, _ in metric_p_columns:
        result[f"{metric}_group_fdr_q"] = np.nan
        result[f"{metric}_group_fdr_reject"] = False

    topk_result = result.loc[result[selection_column] != all_channels_label]
    if topk_result.empty:
        raise ValueError("No Top-K results are available for across-K FDR.")

    grouped = topk_result.groupby(
        list(family_columns), sort=False, dropna=False,
    )
    for _, group in grouped:
        row_indices = group.index
        for metric, p_column in metric_p_columns:
            q_values = _benjamini_hochberg_adjust(
                group[p_column].to_numpy(dtype=float)
            )
            result.loc[row_indices, f"{metric}_group_fdr_q"] = q_values
            result.loc[row_indices, f"{metric}_group_fdr_reject"] = (
                q_values <= alpha
            )

    return result


#%% 9 LOSO group summary and Kcrit/Mcrit

def _t_interval_summary(
    values: np.ndarray,
    confidence_level: float,
) -> dict[str, float]:
    """Summarize finite observations with a two-sided t interval.

    Remove NaN and Inf before calculating the mean and median. With
    at least two observations, also calculate sample SD, SEM, and CI.

    Args:
        values: One-dimensional numeric array. For inference, values
            should represent independent units suitable for a t CI.
        confidence_level: Confidence level, such as 0.95.

    Returns:
        Dictionary with ``mean``, ``median``, ``std``, ``sem``,
        ``ci_low``, and ``ci_high``. All are NaN for empty input;
        with one finite value, only mean and median are available.
    """
    # Summarize finite observations only.
    values = values[np.isfinite(values)]

    # Without observations, no statistic can be calculated.
    if values.size == 0:
        return {
            key: np.nan
            for key in ("mean", "median", "std", "sem", "ci_low", "ci_high")
        }

    # One observation suffices for mean and median.
    mean = float(values.mean())
    median = float(np.median(values))

    # One observation is insufficient for sample SD or a t CI.
    if values.size == 1:
        return {
            "mean": mean,
            "median": median,
            "std": np.nan,
            "sem": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        }

    # Calculate sample SD with ddof=1, then the SEM.
    std = float(values.std(ddof=1))
    sem = std / np.sqrt(values.size)

    # Use a t critical value with n-1 degrees of freedom.
    alpha = 1.0 - confidence_level
    half_width = float(
        stats.t.ppf(1.0 - alpha / 2.0, values.size - 1,) * sem
    )

    # Center the two-sided interval on the sample mean.
    return {
        "mean": mean,
        "median": median,
        "std": std,
        "sem": sem,
        "ci_low": mean - half_width,
        "ci_high": mean + half_width,
    }

def summarize_loso_channel_performance(
    subject_results: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    subject_column: str = "held_out_subject",
    confidence_level: float = 0.95,
    metrics: Sequence[str] = (
        "bac_mean",
        "cohen_kappa_mean",
        "redundancy",
        "bac_delta_vs_all",
        "cohen_kappa_delta_vs_all",
        "redundancy_delta_vs_all",
    ),
) -> pd.DataFrame:
    """Summarize LOSO metrics with equal weight per held-out subject.

    Each subject may occur once per condition. For each metric, compute
    the mean, median, sample SD, SEM, and two-sided t CI across subjects.
    The statistical unit is the subject, not a CV fold.

    Output prefixes are ``bac`` for ``bac_mean`` and ``cohen_kappa``
    for ``cohen_kappa_mean``. Other metrics retain their column names.

    Args:
        subject_results: Metrics for each held-out subject.
        group_columns: Columns defining one experimental condition.
        subject_column: Subject identifier column. Defaults to
            ``"held_out_subject"``.
        confidence_level: Confidence level strictly between 0 and 1.
            Defaults to 0.95.
        metrics: Metric columns to summarize across subjects.

    Returns:
        One row per condition, with grouping columns and ``n_subjects``.
        Each metric produces ``mean``, ``median``, ``std``, ``sem``,
        ``ci_low``, and ``ci_high`` fields. For example, ``bac_mean``
        yields ``bac_mean``, ``bac_sem``, and ``bac_ci_low``.

    Raises:
        ValueError: Invalid confidence level, missing columns, or
            duplicate subjects within a condition.
    """
    # Require a confidence level strictly between 0 and 1.
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1.")

    # Preserve grouping column order for validation and output.
    group_columns = list(group_columns)

    # Gather grouping, subject, and metric columns.
    required = {
        *group_columns,
        subject_column,
        *metrics,
    }

    # Report missing columns before grouping.
    missing = required - set(subject_results.columns)
    if missing:
        raise ValueError(f"subject_results is missing columns: {sorted(missing)}")

    # Each subject contributes one observation per condition.
    if subject_results.duplicated(
        [
            *group_columns,
            subject_column,
        ]
    ).any():
        raise ValueError("Duplicate held-out subjects within a condition.")

    # Produce one summary row per condition.
    rows: list[dict[str, Any]] = []

    for key, group in subject_results.groupby(
        group_columns,
        sort=False,
        dropna=False,
    ):
        # Normalize a single grouping key to a tuple.
        key = key if isinstance(key, tuple) else (key,)

        # Add grouping keys to the current output row.
        row = dict(zip(group_columns, key, strict=True))

        # Count distinct held-out subjects in this condition.
        row["n_subjects"] = int(group[subject_column].nunique())

        for metric in metrics:
            # Use short prefixes for the two classification metrics.
            if metric == "bac_mean":
                prefix = "bac"
            elif metric == "cohen_kappa_mean":
                prefix = "cohen_kappa"
            else:
                prefix = metric

            # Summarize subject-level values and their two-sided t CI.
            summary = _t_interval_summary(
                group[metric].to_numpy(dtype=float),
                confidence_level,
            )

            # Add statistics such as bac_mean and bac_ci_low.
            row.update(
                {
                    f"{prefix}_{name}": value
                    for name, value in summary.items()
                }
            )

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_group_critical_k(
    group_summary: pd.DataFrame,
    *,
    criterion_metric: str,
    criterion_threshold: float,
    candidate_specs: Sequence[tuple[str, int]],
    selection_column: str = "selection_label",
    n_channels_column: str = "n_channels",
    all_channels_label: str = "all",
    bac_column: str = "bac_mean",
    kappa_column: str = "cohen_kappa_mean",
) -> pd.DataFrame:
    """Find the smallest electrode count Kcrit meeting a target.

    Multiply the all-electrode group metric by ``criterion_threshold``
    to obtain the target. Check candidates in ascending electrode count
    and select the first one meeting that target.

    Call separately for BAC and Cohen's kappa. The all-electrode row
    supplies the baseline and is also a candidate. ``candidate_specs``
    must match the ``(selection_label, n_channels)`` pairs in the data.

    Args:
        group_summary: Cross-subject performance by electrode count
            for one experimental condition.
        criterion_metric: ``"bac"`` or ``"cohen_kappa"``.
        criterion_threshold: Retained fraction of all-electrode
            performance, within ``(0, 1]``.
        candidate_specs: Configured labels and counts, such as
            ``[("top_4", 4), ("all", 64)]``.
        selection_column: Electrode-set label column.
        n_channels_column: Electrode count column.
        all_channels_label: Label for the all-electrode condition.
        bac_column: Group mean BAC column.
        kappa_column: Group mean Cohen's kappa column.

    Returns:
        One-row DataFrame with Kcrit, its electrode set, target,
        all-electrode baseline, and BAC and kappa at Kcrit.

    Raises:
        ValueError: Invalid metric or threshold, missing columns,
            mismatched candidates, nonunique all-electrode baseline,
            or nonpositive all-electrode Cohen's kappa.
        RuntimeError: No candidate reaches the target.
    """
    # Map each criterion metric to its result column.
    metric_columns = {
        "bac": bac_column,
        "cohen_kappa": kappa_column,
    }

    # Normalize case and surrounding whitespace in the metric name.
    criterion_metric = str(criterion_metric).strip().lower()
    if criterion_metric not in metric_columns:
        raise ValueError(
            "criterion_metric must be 'bac' or 'cohen_kappa'."
        )

    # Retained performance must be above 0 and at most 100%.
    if not 0.0 < float(criterion_threshold) <= 1.0:
        raise ValueError("criterion_threshold must lie within (0, 1].")

    # Validate columns needed for candidates and both metrics.
    required_columns = {
        selection_column,
        n_channels_column,
        bac_column,
        kappa_column,
    }
    missing_columns = required_columns - set(group_summary.columns)
    if missing_columns:
        raise ValueError(
            "group_summary is missing columns required for Kcrit: "
            f"{sorted(missing_columns)}"
        )

    # Normalize labels on a copy to preserve the caller's data.
    data = group_summary.copy()
    data[selection_column] = data[selection_column].astype(str).str.strip()

    # Convert counts and metrics to numbers; invalid values become NaN.
    for column in (n_channels_column, bac_column, kappa_column):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Reject unparseable, NaN, and infinite values.
    if not np.isfinite(
        data[[n_channels_column, bac_column, kappa_column]].to_numpy(float)
    ).all():
        raise ValueError("Kcrit input contains NaN or Inf.")

    # Normalize each configured candidate to a (label, count) tuple.
    expected_specs: list[tuple[str, int]] = []
    for selection_label, n_channels in candidate_specs:
        spec = (str(selection_label).strip(), int(n_channels))
        if spec[1] < 1:
            raise ValueError(f"Candidate electrode count must be positive: {spec}")
        expected_specs.append(spec)

    # Require candidates without duplicate label-count pairs.
    if not expected_specs:
        raise ValueError("candidate_specs cannot be empty.")
    if len(expected_specs) != len(set(expected_specs)):
        raise ValueError("candidate_specs contains duplicate label-K pairs.")

    # Collect the label-count pairs observed in the group results.
    observed_specs = set(
        zip(
            data[selection_column],
            data[n_channels_column].astype(int),
            strict=True,
        )
    )
    expected_spec_set = set(expected_specs)

    # Results must cover exactly the configured candidates.
    missing_specs = expected_spec_set - observed_specs
    unexpected_specs = observed_specs - expected_spec_set
    if missing_specs or unexpected_specs:
        raise ValueError(
            "Group results do not match ELECTRODE_COUNT_REQUESTS. "
            f"Missing: {sorted(missing_specs)}; "
            f"unexpected: {sorted(unexpected_specs)}."
        )

    # Each label-count pair may appear only once.
    if data.duplicated([selection_column, n_channels_column]).any():
        raise ValueError("group_summary has duplicate label-K rows.")

    # Find the unique all-electrode baseline.
    all_rows = data.loc[data[selection_column] == all_channels_label]
    if len(all_rows) != 1:
        raise ValueError(
            "Each condition must have exactly one all-electrode "
            f"baseline; found {len(all_rows)}."
        )

    baseline_row = all_rows.iloc[0]
    baseline_bac = float(baseline_row[bac_column])
    baseline_kappa = float(baseline_row[kappa_column])

    # Both criteria require a positive all-electrode kappa.
    if baseline_kappa <= 0.0:
        raise ValueError(
            "All-electrode mean Cohen's kappa must be positive to "
            "define Kcrit using a relative performance target."
        )

    # Select the criterion metric and calculate its target.
    criterion_column = metric_columns[criterion_metric]
    baseline_value = float(baseline_row[criterion_column])
    criterion_target = float(criterion_threshold) * baseline_value

    # Sort by count so the first passing candidate has the smallest K.
    # The label gives a stable order for equal counts.
    candidates = data.sort_values(
        [n_channels_column, selection_column],
        kind="mergesort",
    ).reset_index(drop=True)

    # Find candidates that meet or exceed the target.
    criterion_values = candidates[criterion_column].to_numpy(float)
    passing_indices = np.flatnonzero(
        criterion_values >= criterion_target
    )
    if passing_indices.size == 0:
        raise RuntimeError(
            "No candidate, including all electrodes, meets the target."
        )

    # Record the first passing candidate's count and label.
    selected_index = int(passing_indices[0])
    selected_row = candidates.iloc[selected_index]
    kcrit = int(selected_row[n_channels_column])
    kcrit_label = str(selected_row[selection_column])
    all_n_channels = int(baseline_row[n_channels_column])

    # Check that every smaller candidate falls below the target.
    lower_rows = candidates.loc[
        candidates[n_channels_column] < kcrit
    ]
    lower_all_below = bool(
        (lower_rows[criterion_column] < criterion_target).all()
    )

    # Add condition columns, each of which must have one value.
    metadata: dict[str, Any] = {}
    for column in ("ica_type", "timewin_name", "BG_name"):
        if column not in data.columns:
            continue

        values = data[column].drop_duplicates()
        if len(values) != 1:
            raise ValueError(f"{column} must identify one condition.")

        metadata[column] = values.iloc[0]

    # Combine the criterion, baseline, and performance at Kcrit.
    result_row = {
        **metadata,
        "criterion_metric": criterion_metric,
        "criterion_threshold": float(criterion_threshold),
        "criterion_target": criterion_target,
        "all_n_channels": all_n_channels,
        "all_bac_mean": baseline_bac,
        "all_cohen_kappa_mean": baseline_kappa,
        "kcrit": kcrit,
        "kcrit_selection_label": kcrit_label,
        "kcrit_is_all": bool(kcrit_label == all_channels_label),
        "kcrit_is_reduced": bool(kcrit < all_n_channels),
        "kcrit_reduction": int(all_n_channels - kcrit),
        "kcrit_reduction_ratio": float(1.0 - kcrit / all_n_channels),
        "bac_at_kcrit": float(selected_row[bac_column]),
        "cohen_kappa_at_kcrit": float(selected_row[kappa_column]),
        "lower_k_all_below_target": lower_all_below,
    }

    return pd.DataFrame([result_row])


def build_critical_montage(
    critical_summary: pd.DataFrame,
    group_ranking: pd.DataFrame,
    *,
    electrode_column: str = "ch_names",
    primary_score_column: str = "mean_rank_final_score",
    display_rank_column: str = "display_rank",
) -> pd.DataFrame:
    """Build Mcrit with Kcrit electrodes from the group ranking.

    Follow Step 2 display_rank, which already applies the three-key
    score priority. Take the first ``Kcrit`` electrodes and attach
    the Kcrit summary.

    Args:
        critical_summary: One-row Kcrit summary containing ``kcrit``,
            ``all_n_channels``, and other fields to add to Mcrit.
        group_ranking: Cross-subject ranking of all electrodes.
        electrode_column: Electrode name column.
        primary_score_column: Mean score used for the boundary tie flag.
        display_rank_column: Unique Step 2 ordering of all electrodes.

    Returns:
        DataFrame with exactly ``Kcrit`` selected electrodes, their
        full ranks, Kcrit summary, and boundary-score tie flag.

    Raises:
        ValueError: Invalid summary size, missing ranking columns,
            mismatched electrode counts, invalid Kcrit, duplicate names,
            or nonfinite scores.
        KeyError: A required Kcrit summary field is missing.
        RuntimeError: Mcrit row count differs from Kcrit.
    """
    # The summary must specify exactly one Kcrit value.
    if len(critical_summary) != 1:
        raise ValueError("critical_summary must have exactly one row.")

    # Read Kcrit and the all-electrode count.
    summary_row = critical_summary.iloc[0]
    kcrit = int(summary_row["kcrit"])
    all_n_channels = int(summary_row["all_n_channels"])

    # Check the Step 2 order and mean score needed for diagnostics.
    required_columns = {
        electrode_column,
        primary_score_column,
        display_rank_column,
    }
    missing_columns = required_columns - set(group_ranking.columns)
    if missing_columns:
        raise ValueError(
            "group_ranking is missing columns required for Mcrit: "
            f"{sorted(missing_columns)}"
        )

    # The group ranking should contain every electrode.
    if len(group_ranking) != all_n_channels:
        raise ValueError(
            "Group ranking count differs from all-electrode count: "
            f"{len(group_ranking)} != {all_n_channels}."
        )

    # Kcrit must fit within the all-electrode ranking.
    if not 1 <= kcrit <= all_n_channels:
        raise ValueError(f"Kcrit is out of range: {kcrit}.")

    # Unique electrode names ensure a deterministic final order.
    if group_ranking[electrode_column].astype(str).duplicated().any():
        raise ValueError("group_ranking contains duplicate electrode names.")

    # Use the exact overall order published by Step 2.
    ranking = group_ranking.copy()
    for column in (primary_score_column, display_rank_column):
        ranking[column] = pd.to_numeric(ranking[column], errors="coerce")

    values = ranking[
        [primary_score_column, display_rank_column]
    ].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Mcrit ranking contains NaN or Inf.")

    # The display order must contain every integer from 1 through N.
    display_ranks = ranking[display_rank_column].to_numpy(float)
    expected = np.arange(1, len(ranking) + 1, dtype=float)
    if not np.array_equal(np.sort(display_ranks), expected):
        raise ValueError("display_rank must contain each integer from 1 to N.")

    ranking[electrode_column] = ranking[electrode_column].astype(str)
    ranking = ranking.sort_values(
        display_rank_column, kind="mergesort"
    ).reset_index(drop=True)
    ranking["critical_rank"] = np.arange(1, len(ranking) + 1)

    # This flag checks only whether rounded mean comparison keys tie.
    # Median and SD may still distinguish the boundary electrodes.
    boundary_primary_tie = False
    if kcrit < len(ranking):
        rounded_means = ranking[primary_score_column].round(
            RANK_SORT_DECIMALS
        )
        boundary_primary_tie = bool(
            rounded_means.iloc[kcrit - 1] == rounded_means.iloc[kcrit]
        )

    # Select the first Kcrit electrodes from the full ranking.
    montage = ranking.head(kcrit).copy()

    # Choose Kcrit summary fields to attach to each selected row.
    summary_columns = [
        "criterion_metric",
        "criterion_threshold",
        "criterion_target",
        "all_n_channels",
        "all_bac_mean",
        "all_cohen_kappa_mean",
        "kcrit",
        "kcrit_selection_label",
        "kcrit_is_all",
        "kcrit_is_reduced",
        "kcrit_reduction",
        "kcrit_reduction_ratio",
        "bac_at_kcrit",
        "cohen_kappa_at_kcrit",
    ]

    # Insert summary fields before each electrode's ranking fields.
    for insert_position, column in enumerate(summary_columns):
        montage.insert(insert_position, column, summary_row[column])

    # Record whether primary scores near the boundary are close.
    montage.insert(
        len(summary_columns),
        "boundary_primary_score_tie",
        boundary_primary_tie,
    )

    # Verify the final electrode count.
    if len(montage) != kcrit:
        raise RuntimeError("Mcrit electrode count differs from Kcrit.")

    return montage
