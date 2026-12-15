# -*- coding: utf-8 -*-
"""
Step 3: LOSO Top-K selection, repeated CV, and random baselines.

Purpose:
    Use Step 2 electrode scores and preprocessed EEG Epochs to select
    Top-K electrodes for each held-out subject. Evaluate classification
    performance against random electrode sets of the same size.

Main workflow:
    1. Search random-forest hyperparameters (Section 4):
       - Read Epochs on electrodes shared across subjects and apply CAR.
       - Run repeated stratified CV and grid search within each subject.
       - Select group parameters from subject-level validation results.

    2. Evaluate LOSO Top-K and all electrodes (Section 5):
       - Leave out one subject and rank shared electrodes using only
         the other subjects' scores.
       - Fix a Top-K or all-electrode set and run repeated stratified
         CV within the held-out subject.
       - Record BAC, Cohen's kappa, redundancy, and fold scores.

    3. Build Random-K baselines and randomization tests (Section 5):
       - Repeatedly draw K electrodes for each non-all K and evaluate
         them with the same procedure.
       - Compute subject- and group-level effects and one-sided
         empirical p-values.
       - Apply BH-FDR correction across K to group results.

    4. Summarize groups and critical electrode sets (Section 5):
       - Weight held-out subjects equally when summarizing performance
         and changes relative to all electrodes.
       - Find separate BAC and kappa Kcrit values at specified fractions
         of all-electrode performance.
       - Build each Mcrit electrode table from Step 2 group rankings.

    5. Combine conditions (Section 6):
       - Save each condition and create all_conditions summary files.

Input:
    data/2_preprocessed/sub{subject:02d}/
        sub{subject:02d}_{ica_type}_{timewin_name}_{BG_name}-epo.fif

    results/ML_electrode_selection_current/
        scores/
            sub{subject:02d}_{ica_type}_{timewin_name}_{BG_name}_results.csv
        features/sub{subject:02d}_{ica_type}_{timewin_name}_{BG_name}-info.fif
        ranking_consistency/
            group_{ica_type}_{timewin_name}_{BG_name}_classic_importance.csv

Output:
    results/ML_electrode_selection_current/loso_performance/
        hyperparameter_search_repeated_cv/
            Subject search records, group parameter choices, and manifest.
        task_cache/
            Resumable cache for Top-K and Random-K tasks.
        *_loso_subject_performance.csv、*_loso_cv_scores_raw.csv
            Held-out subject summaries and fold scores.
        *_random_electrode_*.csv
            Random baselines, tests, and optional fold scores.
        *_loso_group_summary.csv、*_critical_summary.csv、*_critical_montage.csv
            Group metrics, Kcrit, and Mcrit.
        all_conditions_*.csv
            Corresponding results combined across conditions.

Notes:
    Relative paths start at the working directory when the script runs.
    The held-out subject is excluded from electrode ranking, but group
    hyperparameters use search results from all subjects, including the
    held-out subject. This is not a strictly independent nested LOSO
    estimate. Sections 4, 5, and 6 run at module level; check paths
    and parameters before running.

Last modified: 2026-10-06.
"""


#%% 1. Confirm the working directory

import gc
import hashlib
from itertools import product
from pathlib import Path

# Relative input and output paths start at the current directory.
current_path = Path.cwd()
print("Current directory:", current_path)


#%% 2. Import dependencies and project tools

import mne
import pandas as pd
from sklearn.base import clone

from config.IBCIC2020Track3_config import Config
from utility.electrode_selection import (
    RANK_SORT_DECIMALS,
    build_subject_electrode_matrix,

)
from utility.ML_decoding_RepeatedCV import (
    build_analysis_signature,
    evaluate_selected_K_task,
    evaluate_random_K_task,
    build_rf_pipeline,
    grid_search_records_match_param_grid,
    load_condition_common_channels,
    load_params_from_csv,
    load_subject_all_common_channel_data,
    select_best_hyperparams_from_sklearn_records,
    sklearn_train_valid_grid_search,
    summarize_group_randomization_test,
    summarize_loso_channel_performance,
    summarize_subject_random_baseline,
    summarize_group_critical_k,
    build_critical_montage,
    add_across_k_fdr_correction,
    add_all_channel_deltas,
    rank_channels_from_loso_training,
)


#%% 3. Set experiment parameters

# 3.1 Conditions and random seed
CONFIG = Config()
RANDOM_STATE = CONFIG.random_state
SUB_LIST = list(CONFIG.sub_list)
BG_NAME_LIST = ["Gamma"]
TIMEWIN_NAME_LIST = ["0_2000"]
ICA_TYPE_LIST = ["clean"]


# 3.2 Input, output, and cache directories
# Share the Step 2 results root; create directories when needed.
DATA_DIR = Path("./data/2_preprocessed")
OUTPUT_DIR = Path("./results/ML_electrode_selection")
FEATURES_DIR = OUTPUT_DIR / "features"
SCORES_DIR = OUTPUT_DIR / "scores"
LOSO_DIR = OUTPUT_DIR / "loso_performance"
HYPERPARAMETER_SEARCH_DIR = LOSO_DIR / "hyperparameter_search_repeated_cv"
RANKING_DIR = OUTPUT_DIR / "ranking_consistency"
TASK_CACHE_DIR = LOSO_DIR / "task_cache"

for directory in (
    LOSO_DIR,
    HYPERPARAMETER_SEARCH_DIR,
    TASK_CACHE_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

# 3.3 Electrode ranking and candidate counts
# Compare rounded mean descending, rounded median descending,
# then rounded sample SD ascending across training subjects.
SELECTION_SCORE_COLUMN = "rank_final_score"
SELECTION_RANKING_POLICY = (
    f"mean_median_std_all_round{RANK_SORT_DECIMALS}"
)

ELECTRODE_COUNT_REQUESTS = [
    4, 8, 12, 16, 20, 24, 28, 32,
    36, 40, 44, 48, 52, 56, 60,
    "all",
]


# 3.4 Repeated stratified CV within subjects and parallel jobs
CV_N_SPLITS = 3
CV_N_REPEATS = 2
N_JOBS = 6


# 3.5 Random-K baseline
# Draw K electrodes each time and use the Top-K evaluation procedure.
# With plus-one correction, minimum p is 1 / (iterations + 1).
RANDOM_BASELINE_N_ITERATIONS = 1000
RANDOM_BASELINE_CONFIDENCE_LEVEL = 0.95

# Fold-level random scores use substantial memory and disk space.
# Set False when only summaries are needed.
SAVE_RANDOM_BASELINE_CV_SCORES = True


# 3.6 Group intervals, significance, and Kcrit thresholds
GROUP_CONFIDENCE_LEVEL = 0.95
RANDOMIZATION_P_THRESHOLD = 0.05
ACROSS_K_FDR_ALPHA = 0.05

# Find the smallest K meeting each all-electrode BAC/kappa fraction.
BACC_THRESHOLD = 0.90
KAPPA_THRESHOLD = 0.90


# 3.7 Average reference after selection and electrode redundancy
APPLY_CAR_AFTER_SELECTION = True
REDUNDANCY_METHOD = "gaussian_rank"


# 3.8 Resumable task cache
# False reuses matching cache entries; True recomputes all tasks.
OVERWRITE_TASK_CACHE = False

# This manual version contributes to the analysis signature.
# Changing it prevents reuse of old task cache entries.
ANALYSIS_CACHE_VERSION = "20261006"


# 3.9 Random-forest hyperparameter search
RUN_HYPERPARAMETER_SEARCH = True
OVERWRITE_HYPERPARAMETER_SEARCH = False

# Scalars are fixed values; lists are candidates for the search.
RF_PARAM_GRID = {
    "RF__n_estimators": 1000,
    "RF__criterion": ["gini"],
    "RF__max_depth": [3, 5, 8, 10, 15, None],
    "RF__min_samples_split": [2, 5, 10, 15],
    "RF__min_samples_leaf": [1],
    "RF__max_features": ["sqrt"],
    "RF__class_weight": ["balanced"],
}

HYPERPARAMETER_EXPERIMENT_NAME = "gridsearch_repeated_cv"

#%% 4. Search and summarize random-forest parameters

# Search and final evaluation clone the same unfitted base Pipeline.
base_classifier_pipeline = build_rf_pipeline(
    n_jobs=1,
    random_state=RANDOM_STATE,
)

# 4.1 Search parameters per subject using all shared electrodes

# Later steps read saved search records even when search is disabled.
if RUN_HYPERPARAMETER_SEARCH:

    # Search each ICA type, time window, and band independently.
    for ica_type, timewin_name, BG_name in product(
        ICA_TYPE_LIST,
        TIMEWIN_NAME_LIST,
        BG_NAME_LIST,
    ):
        condition_name = f"{ica_type}_{timewin_name}_{BG_name}"

        condition_search_dir = HYPERPARAMETER_SEARCH_DIR / condition_name
        condition_search_dir.mkdir(parents=True, exist_ok=True,)

        # Intersect subject score tables; reference Info sets channel order.
        common_channels = load_condition_common_channels(
            condition_name=condition_name,
            subject_list=SUB_LIST,
            scores_dir=SCORES_DIR,
            ref_info_path=(
                FEATURES_DIR
                / f"sub{SUB_LIST[0]:02d}_{condition_name}-info.fif"
            ),
            electrode_column="ch_names",
        )

        dataset_rows = []

        print("\n" + "=" * 78)
        print("Per-subject repeated stratified CV search:",condition_name,)
        print("Number of shared electrodes:", len(common_channels),)


        # Search each subject separately; reuse valid prior records.
        for sub_i in SUB_LIST:

            subject_search_dir = condition_search_dir/ f"sub{sub_i:02d}"

            records_path = (
                subject_search_dir
                / HYPERPARAMETER_EXPERIMENT_NAME
                / "grid_search_records.csv"
            )

            # Check grid, subject, and CV folds, but not input data changes.
            if records_path.exists() and not OVERWRITE_HYPERPARAMETER_SEARCH:
                if grid_search_records_match_param_grid(
                    records_path,
                    RF_PARAM_GRID,
                    n_splits=CV_N_SPLITS,
                    n_repeats=CV_N_REPEATS,
                    sub_idx=sub_i,
                ):
                    print(f"Reusing repeated CV search records for sub{sub_i:02d}.")
                    continue
                print(
                    f"Search records for sub{sub_i:02d} do not match "
                    "the current grid or CV folds; searching again."
                )

            # Load all shared electrodes and apply CAR before searching.
            X_tuning, y_tuning, dataset_row = (
                load_subject_all_common_channel_data(
                    sub_i=sub_i,
                    condition_name=condition_name,
                    common_channels=common_channels,
                    epochs_folder_dir=DATA_DIR/ f"sub{sub_i:02d}",
                    apply_car=True,
                    epochs_filename_template=(
                        "sub{subject:02d}_{condition_name}-epo.fif"
                    ),
                )
            )

            dataset_rows.append(dataset_row)


            # Clone Pipeline; parallelize CV, not individual forests.
            search_pipeline = clone(
                base_classifier_pipeline
            ).set_params(RF__n_jobs=1)


            # Save fold-level and summary results for each parameter set.
            sklearn_train_valid_grid_search(
                X=X_tuning,
                y=y_tuning,
                estimator=search_pipeline,
                param_grid=RF_PARAM_GRID,
                save_dir=subject_search_dir,
                scoring="balanced_accuracy",
                n_splits=CV_N_SPLITS,
                n_repeats=CV_N_REPEATS,
                random_state=RANDOM_STATE,
                sub_idx=sub_i,
                experiment_name=HYPERPARAMETER_EXPERIMENT_NAME,
                n_jobs=N_JOBS,
                verbose=1,
            )

            # Release large subject arrays and search objects promptly.
            del X_tuning, y_tuning, search_pipeline,
            gc.collect()


        # Merge new and old dataset summaries, keeping current records.
        if dataset_rows:
            dataset_summary_path = (
                condition_search_dir
                / "repeated_cv_search_dataset_summary.csv"
            )

            dataset_summary_frames = [pd.DataFrame(dataset_rows)]

            if dataset_summary_path.exists():
                dataset_summary_frames.insert(
                    0,
                    pd.read_csv(dataset_summary_path),
                )

            (
                pd.concat(dataset_summary_frames, ignore_index=True,)
                .drop_duplicates("subject", keep="last",)
                .sort_values("subject")
                .to_csv(
                    dataset_summary_path,
                    index=False,
                    encoding="utf-8-sig",
                )
            )


# 4.2 Summarize subject searches and choose parameters per condition
# Average CV validation scores per subject, then weight subjects equally.
# The held-out subject contributes here, so this is not nested LOSO.
all_condition_group_best = []

for ica_type, timewin_name, BG_name in product(
    ICA_TYPE_LIST,
    TIMEWIN_NAME_LIST,
    BG_NAME_LIST,
):
    condition_name = f"{ica_type}_{timewin_name}_{BG_name}"

    condition_search_dir = HYPERPARAMETER_SEARCH_DIR / condition_name

    selection_dir = condition_search_dir / "group_selection"

    # Sort by validation mean, then subject SD and parameter index.
    selection_result = (
        select_best_hyperparams_from_sklearn_records(
            records_source=condition_search_dir,
            save_dir=selection_dir,
            pattern="grid_search_records.csv",
            subject_col="sub_idx",

            # Each parameter set must cover all configured subjects.
            min_subjects_for_group=len(SUB_LIST),
        )
    )

    group_best = selection_result["group_best"].copy()

    group_best.insert(0, "ica_type", ica_type,)
    group_best.insert(1, "timewin_name", timewin_name,)
    group_best.insert(2, "BG_name", BG_name,)
    group_best.insert(3, "condition_name", condition_name,)

    all_condition_group_best.append(group_best)

    print("\nBest group parameters for condition:", condition_name,)
    print(selection_result["manifest"]["group_best_params"])
    print("Selection metric:", selection_result["manifest"]["selection_metric"],)


# 4.3 Save the best parameters per condition for Section 5
all_condition_group_best_df = pd.concat(
    all_condition_group_best,
    ignore_index=True,
)

group_best_params_csv = (
    HYPERPARAMETER_SEARCH_DIR
    / "all_condition_group_best_params.csv"
)

all_condition_group_best_df.to_csv(
    group_best_params_csv,
    index=False,
    encoding="utf-8-sig",
)

print("\nGroup best-parameter summary:", group_best_params_csv.resolve(),)

#%% 5. Run LOSO Top-K and Random-K analyses by condition
all_subject_performance = []
all_cv_scores = []
all_group_summaries = []
all_bac_critical_summaries = []
all_kappa_critical_summaries = []
all_bac_critical_montages = []
all_kappa_critical_montages = []
all_random_baseline_raw = []
all_random_baseline_subject_summaries = []
all_random_baseline_group_tests = []
all_random_baseline_cv_scores = []

# Process conditions separately, then collect their results.
for ica_type, timewin_name, BG_name in product(
    ICA_TYPE_LIST,
    TIMEWIN_NAME_LIST,
    BG_NAME_LIST,
):
    condition_name = f"{ica_type}_{timewin_name}_{BG_name}"

    # 5.0 Load group parameters and build the evaluation Pipeline.
    # Use one forest job to avoid nested parallelism with CV.
    best_params, best_param_row = load_params_from_csv(
        csv_path=group_best_params_csv,
        ica_type=ica_type,
        timewin_name=timewin_name,
        BG_name=BG_name,
        selection_rank=1,
    )

    final_params = dict(best_params)
    final_params.update({"RF__n_jobs": 1,})

    classifier_pipeline = clone(
        base_classifier_pipeline
    ).set_params(**final_params)

    print("\n" + "=" * 78)
    print("LOSO analysis condition:", condition_name)
    print("Best group random-forest parameters from CSV:", best_params)
    print("Best group parameter ID:", best_param_row.get("param_id", ""))
    print("Final forest tree count:", classifier_pipeline.named_steps["RF"].n_estimators,)

    # Prepare paths for subject, fold, group, random, and Kcrit results.
    condition_subject_path = (
        LOSO_DIR / f"{condition_name}_loso_subject_performance.csv"
    )
    condition_cv_path = (
        LOSO_DIR / f"{condition_name}_loso_cv_scores_raw.csv"
    )
    condition_group_path = (
        LOSO_DIR / f"{condition_name}_loso_group_summary.csv"
    )
    condition_bac_critical_summary_path = (
        LOSO_DIR / f"{condition_name}_bac_critical_summary.csv"
    )
    condition_kappa_critical_summary_path = (
        LOSO_DIR / f"{condition_name}_cohen_kappa_critical_summary.csv"
    )
    condition_bac_montage_path = (
        LOSO_DIR / f"{condition_name}_bac_critical_montage.csv"
    )
    condition_kappa_montage_path = (
        LOSO_DIR / f"{condition_name}_cohen_kappa_critical_montage.csv"
    )
    condition_random_raw_path = (
        LOSO_DIR / f"{condition_name}_random_electrode_baseline_raw.csv"
    )
    condition_random_subject_summary_path = (
        LOSO_DIR / f"{condition_name}_random_electrode_subject_summary.csv"
    )
    condition_random_group_test_path = (
        LOSO_DIR / f"{condition_name}_random_electrode_group_test.csv"
    )
    condition_random_cv_path = (
        LOSO_DIR / f"{condition_name}_random_electrode_cv_scores_raw.csv"
    )

    # 5.1 Read and validate Step 2 subject electrode scores.
    subject_score_tables = []

    for sub_i in SUB_LIST:
        score_path = SCORES_DIR / (
            f"sub{sub_i:02d}_{condition_name}_results.csv"
        )
        if not score_path.exists():
            raise FileNotFoundError(
                f"Missing subject electrode score file: {score_path}"
            )

        subject_df = pd.read_csv(score_path)

        # Require subject, electrode name, and configured ranking score.
        required_columns = {"subject", "ch_names", SELECTION_SCORE_COLUMN,}

        missing_columns = required_columns - set(subject_df.columns)
        if missing_columns:
            raise ValueError(
                f"{score_path.name} is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        # Match the CSV subject ID to its filename.
        try:
            subject_values = pd.to_numeric(
                subject_df["subject"],
                errors="raise",
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{score_path.name} must have a numeric subject ID."
            ) from exc

        if not (subject_values == int(sub_i)).all():
            unique_subjects = sorted(
                pd.unique(subject_values).tolist()
            )
            raise ValueError(
                f"{score_path.name} subject IDs do not match "
                f"sub{sub_i:02d}; found {unique_subjects}"
            )

        subject_df["subject"] = subject_values.astype(int)

        subject_score_tables.append(subject_df)

    all_scores_long = pd.concat(subject_score_tables, ignore_index=True,)

    # Score matrix rows are subjects; reference Info orders electrodes.
    reference_info_path = FEATURES_DIR / (
        f"sub{SUB_LIST[0]:02d}_{condition_name}-info.fif"
    )
    if not reference_info_path.exists():
        raise FileNotFoundError(
            f"Missing reference Info file: {reference_info_path}"
        )
    reference_info = mne.io.read_info(
        reference_info_path,
        verbose="ERROR",
    )

    subject_score_matrix = build_subject_electrode_matrix(
        all_results=all_scores_long,
        score_column=SELECTION_SCORE_COLUMN,
        subject_column="subject",
        electrode_column="ch_names",
        reference_channels=reference_info.ch_names,
    )

    common_channels = subject_score_matrix.columns.tolist()
    n_common_channels = len(common_channels)
    print("Number of LOSO subjects:", subject_score_matrix.shape[0])
    print("Number of shared electrodes:", n_common_channels)

    # Save the matrix used for LOSO ranking to inspect each fold.
    subject_score_matrix.to_csv(
        LOSO_DIR / f"{condition_name}_subject_final_score_matrix.csv",
        encoding="utf-8-sig",
    )


    # 5.2 Convert each candidate K to a (label, electrode count) pair.
    # Skip oversized K, remove duplicates, and map the full count to all.
    count_specs = []
    used_counts = set()
    all_requested = False

    for request in ELECTRODE_COUNT_REQUESTS:
        if isinstance(request, str):
            if request.lower() != "all":
                raise ValueError(
                    f"The only string electrode count is 'all'; got {request}"
                )
            all_requested = True
            continue

        k = int(request)
        if k < 1:
            raise ValueError("Electrode count must be a positive integer.")
        if k > n_common_channels:
            print(
                f"Skipping Top-{k}: only {n_common_channels} shared electrodes."
            )
            continue
        if k == n_common_channels:
            all_requested = True
            continue
        if k not in used_counts:
            count_specs.append((f"top_{k}", k))
            used_counts.add(k)

    # Kcrit and all-electrode differences require the all baseline.
    # A numeric K equal to the shared count also requests all.
    if not all_requested:
        raise ValueError(
            "ELECTRODE_COUNT_REQUESTS must include 'all' "
            "to provide the all-electrode baseline for Kcrit."
        )
    count_specs.append(("all", n_common_channels))

    if not count_specs:
        raise ValueError("No electrode count is available for evaluation.")

    print("Electrode counts to evaluate:", count_specs)

    # 5.3 Build the analysis signature for task caching.
    # Include score matrix, Epochs file state, CV, and forest parameters.
    score_matrix_csv = subject_score_matrix.to_csv(
        index=True,
        float_format="%.17g",
    )
    score_matrix_hash = hashlib.sha256(
        score_matrix_csv.encode("utf-8")
    ).hexdigest()
    epoch_sources = []
    for subject in subject_score_matrix.index:
        source_path = (
            DATA_DIR
            / f"sub{int(subject):02d}"
            / f"sub{int(subject):02d}_{condition_name}-epo.fif"
        )
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing Epochs file: {source_path}")
        source_stat = source_path.stat()
        epoch_sources.append(
            {
                "path": str(source_path.resolve()),
                "size": int(source_stat.st_size),
                "mtime_ns": int(source_stat.st_mtime_ns),
            }
        )

    analysis_signature = build_analysis_signature(
        {
            "cache_version": ANALYSIS_CACHE_VERSION,
            "condition_name": condition_name,
            "subject_list": [int(value) for value in subject_score_matrix.index],
            "score_matrix_hash": score_matrix_hash,
            "common_channels": common_channels,
            "cv_n_splits": CV_N_SPLITS,
            "cv_n_repeats": CV_N_REPEATS,
            "random_state": RANDOM_STATE,
            "apply_car": APPLY_CAR_AFTER_SELECTION,
            "redundancy_method": REDUNDANCY_METHOD,
            "selection_ranking_policy": SELECTION_RANKING_POLICY,
            "rf_params": classifier_pipeline.named_steps["RF"].get_params(
                deep=False
            ),
            "epoch_sources": epoch_sources,
        }
    )
    condition_cache_dir = TASK_CACHE_DIR / condition_name

    # 5.4 Evaluate fixed electrode sets per held-out subject.
    # Only ranking excludes this subject; within-subject CV evaluates it.
    condition_subject_rows = []
    condition_cv_rows = []
    condition_random_rows = []
    condition_random_cv_rows = []

    for held_out_subject in subject_score_matrix.index:
        held_out_subject = int(held_out_subject)
        print(f"\nHeld-out subject: sub{held_out_subject:02d}")

        # 5.4.1 Exclude this subject and rank the others by rounded
        # mean descending, median descending, then SD ascending.
        training_group_scores = rank_channels_from_loso_training(
            subject_score_matrix=subject_score_matrix,
            held_out_subject=held_out_subject,
        )
        training_channel_order = training_group_scores.index.tolist()

        # 5.4.2 Read held-out Epochs and keep shared electrodes.
        epochs_path = (
            DATA_DIR
            / f"sub{held_out_subject:02d}"
            / f"sub{held_out_subject:02d}_{condition_name}-epo.fif"
        )
        if not epochs_path.exists():
            raise FileNotFoundError(
                f"Held-out subject Epochs file does not exist: {epochs_path}"
            )

        held_out_epochs = mne.read_epochs(
            epochs_path,
            preload=True,
            verbose="ERROR",
        )

        missing_channels = [
            channel
            for channel in common_channels
            if channel not in held_out_epochs.ch_names
        ]
        if missing_channels:
            raise ValueError(
                f"sub{held_out_subject:02d} Epochs lacks shared electrodes: "
                f"{missing_channels}"
            )

        held_out_epochs = held_out_epochs.copy().pick(common_channels)

        # 5.4.3 Evaluate Top-K, all, and Random-K baselines.
        # Fix electrode sets before within-subject repeated CV.
        for selection_label, n_selected in count_specs:
            selected_channels = training_channel_order[:n_selected]

            # Reuse a completed subject-K task if its signature matches.
            subject_row, cv_raw, selected_reused = (
                evaluate_selected_K_task(
                    condition_cache_dir=condition_cache_dir,
                    analysis_signature=analysis_signature,
                    overwrite_task_cache=OVERWRITE_TASK_CACHE,
                    apply_car_after_selection=APPLY_CAR_AFTER_SELECTION,
                    cv_n_splits=CV_N_SPLITS,
                    cv_n_repeats=CV_N_REPEATS,
                    random_state=RANDOM_STATE,
                    n_jobs=N_JOBS,
                    redundancy_method=REDUNDANCY_METHOD,
                    held_out_epochs=held_out_epochs,
                    held_out_subject=held_out_subject,
                    selected_channels=selected_channels,
                    selection_label=selection_label,
                    training_group_scores=training_group_scores,
                    classifier_pipeline=classifier_pipeline,
                    ica_type=ica_type,
                    timewin_name=timewin_name,
                    bg_name=BG_name,
                )
            )
            condition_subject_rows.append(subject_row)
            condition_cv_rows.append(cv_raw)
            selected_result = subject_row

            print(
                f"  {selection_label:>7s} | "
                f"cache={'reused' if selected_reused else 'computed':>8s} | "
                f"CAR={'selected' if APPLY_CAR_AFTER_SELECTION else 'off':>8s} | "
                f"BAC={selected_result['bac_mean']:.4f} | "
                f"Kappa={selected_result['cohen_kappa_mean']:.4f} | "
                f"Redundancy={selected_result['redundancy']:.4f}"
            )

            # A same-size random baseline is meaningless for all.
            if selection_label == "all":
                continue

            random_k_df, random_k_cv_df, n_random_recomputed = (
                evaluate_random_K_task(
                    condition_cache_dir=condition_cache_dir,
                    analysis_signature=analysis_signature,
                    overwrite_task_cache=OVERWRITE_TASK_CACHE,
                    apply_car_after_selection=APPLY_CAR_AFTER_SELECTION,
                    cv_n_splits=CV_N_SPLITS,
                    cv_n_repeats=CV_N_REPEATS,
                    random_state=RANDOM_STATE,
                    n_jobs=N_JOBS,
                    redundancy_method=REDUNDANCY_METHOD,
                    save_random_baseline_cv_scores=SAVE_RANDOM_BASELINE_CV_SCORES,
                    random_baseline_n_iterations=RANDOM_BASELINE_N_ITERATIONS,
                    held_out_epochs=held_out_epochs,
                    held_out_subject=held_out_subject,
                    selection_label=selection_label,
                    n_selected=n_selected,
                    common_channels=common_channels,
                    training_channel_order=training_channel_order,
                    classifier_pipeline=classifier_pipeline,
                    expected_cv_rows=int(selected_result["n_cv_scores"]),
                    ica_type=ica_type,
                    timewin_name=timewin_name,
                    bg_name=BG_name,
                )
            )

            condition_random_rows.extend(
                random_k_df.to_dict(orient="records")
            )
            if random_k_cv_df is not None:
                condition_random_cv_rows.append(random_k_cv_df)

            print(
                f"           random-{n_selected} x "
                f"{RANDOM_BASELINE_N_ITERATIONS} | "
                f"recomputed={n_random_recomputed} | "
                f"BAC mean={random_k_df['bac_mean'].mean():.4f} | "
                f"Kappa mean={random_k_df['cohen_kappa_mean'].mean():.4f} | "
                f"Redundancy mean={random_k_df['redundancy'].mean():.4f}"
            )

        # Release this subject's Epochs after evaluating all K values.
        del held_out_epochs
        gc.collect()


    # 5.5 Organize subject results and Random-K tests.
    # Pair each Top-K with the same subject's all-electrode result.
    condition_subject_df = pd.DataFrame(condition_subject_rows)
    condition_subject_df = add_all_channel_deltas(
        condition_subject_df,
        key_columns=(
            "held_out_subject",
            "ica_type",
            "timewin_name",
            "BG_name",
        ),
        selection_column="selection_label",
        baseline_label="all",
    )

    condition_cv_df = pd.concat(
        condition_cv_rows,
        ignore_index=True,
    )
    # Each random-result row is one subject, K, and iteration.
    condition_random_raw_df = pd.DataFrame(condition_random_rows)
    if condition_random_raw_df.empty:
        raise ValueError("No random electrode baseline results were generated.")


    # 5.5.1 Compare Top-K with same-K random draws within subjects.
    condition_random_subject_summary_df = (
        summarize_subject_random_baseline(
            selected_results=condition_subject_df,
            random_results=condition_random_raw_df,
            confidence_level=RANDOM_BASELINE_CONFIDENCE_LEVEL,
            p_threshold=RANDOMIZATION_P_THRESHOLD,
        )
        .sort_values(["n_channels", "held_out_subject"])
        .reset_index(drop=True)
    )

    # 5.5.2 Average each random iteration across subjects for group nulls.
    condition_random_group_test_df = summarize_group_randomization_test(
        selected_results=condition_subject_df,
        random_results=condition_random_raw_df,
        confidence_level=RANDOM_BASELINE_CONFIDENCE_LEVEL,
        p_threshold=RANDOMIZATION_P_THRESHOLD,
        group_columns=[
            "ica_type",
            "timewin_name",
            "BG_name",
            "selection_label",
            "n_channels",
        ],
        subject_column="held_out_subject",
        random_iteration_column="random_iteration",
        selection_column="selection_label",
        all_channels_label="all",
        bac_column="bac_mean",
        kappa_column="cohen_kappa_mean",
        redundancy_column="redundancy",
        sort_columns=["n_channels"],
    )

    # 5.5.3 Apply BH-FDR across K to group empirical p-values.
    condition_random_group_test_df = add_across_k_fdr_correction(
        group_randomization_results=condition_random_group_test_df,
        alpha=ACROSS_K_FDR_ALPHA,
        family_columns=(
            "ica_type",
            "timewin_name",
            "BG_name",
        ),
        selection_column="selection_label",
        all_channels_label="all",
    )

    if SAVE_RANDOM_BASELINE_CV_SCORES:
        condition_random_cv_df = pd.concat(
            condition_random_cv_rows, ignore_index=True,
        )
    else:
        condition_random_cv_df = None


    # 5.6 Summarize group LOSO results across held-out subjects.
    # Each subject contributes one mean; intervals use subject variation.

    condition_group_df = summarize_loso_channel_performance(
        subject_results=condition_subject_df,
        group_columns=(
            "ica_type",
            "timewin_name",
            "BG_name",
            "selection_label",
            "n_channels",
        ),
        subject_column="held_out_subject",
        confidence_level=GROUP_CONFIDENCE_LEVEL,
        metrics=(
            "bac_mean",
            "cohen_kappa_mean",
            "redundancy",
            "bac_delta_vs_all",
            "cohen_kappa_delta_vs_all",
            "redundancy_delta_vs_all",
        ),
    ).sort_values("n_channels").reset_index(drop=True)

    # 5.6.1 Find BAC and kappa Kcrit at all-electrode fraction targets.
    condition_bac_critical_df = summarize_group_critical_k(
        condition_group_df,
        criterion_metric="bac",
        criterion_threshold=BACC_THRESHOLD,
        candidate_specs=count_specs,
    )
    condition_kappa_critical_df = summarize_group_critical_k(
        condition_group_df,
        criterion_metric="cohen_kappa",
        criterion_threshold=KAPPA_THRESHOLD,
        candidate_specs=count_specs,
    )

    # 5.6.2 Build Mcrit from the Step 2 all-subject group ranking.
    # This differs from each fold's training-group Top-K ranking.
    group_ranking_path = (
        RANKING_DIR / f"group_{condition_name}_classic_importance.csv"
    )
    if not group_ranking_path.is_file():
        raise FileNotFoundError(
            f"Missing Step 2 all-subject group ranking: {group_ranking_path}"
        )
    condition_group_ranking_df = pd.read_csv(group_ranking_path)
    if "ch_names" not in condition_group_ranking_df.columns:
        raise ValueError(f"{group_ranking_path.name} lacks ch_names column.")
    ranking_channels = set(
        condition_group_ranking_df["ch_names"].astype(str)
    )
    common_channel_set = set(common_channels)
    if ranking_channels != common_channel_set:
        raise ValueError(
            "Step 2 group ranking does not match Step 3 shared electrodes. "
            f"Missing from ranking: {sorted(common_channel_set - ranking_channels)}; "
            f"extra in ranking: {sorted(ranking_channels - common_channel_set)}."
        )
    condition_bac_mcrit_df = build_critical_montage(
        condition_bac_critical_df,
        condition_group_ranking_df,
    )
    condition_kappa_mcrit_df = build_critical_montage(
        condition_kappa_critical_df,
        condition_group_ranking_df,
    )


    # 5.7 Save results at each level for this condition.
    condition_subject_df.to_csv(
        condition_subject_path,
        index=False, encoding="utf-8-sig",
    )
    condition_cv_df.to_csv(
        condition_cv_path,
        index=False, encoding="utf-8-sig",
    )
    condition_group_df.to_csv(
        condition_group_path,
        index=False, encoding="utf-8-sig",
    )
    condition_bac_critical_df.to_csv(
        condition_bac_critical_summary_path,
        index=False, encoding="utf-8-sig",
    )
    condition_kappa_critical_df.to_csv(
        condition_kappa_critical_summary_path,
        index=False, encoding="utf-8-sig",
    )
    condition_bac_mcrit_df.to_csv(
        condition_bac_montage_path,
        index=False, encoding="utf-8-sig",
    )
    condition_kappa_mcrit_df.to_csv(
        condition_kappa_montage_path,
        index=False, encoding="utf-8-sig",
    )
    condition_random_raw_df.to_csv(
        condition_random_raw_path,
        index=False, encoding="utf-8-sig",
    )
    condition_random_subject_summary_df.to_csv(
        condition_random_subject_summary_path,
        index=False, encoding="utf-8-sig",
    )
    condition_random_group_test_df.to_csv(
        condition_random_group_test_path,
        index=False, encoding="utf-8-sig",
    )
    if condition_random_cv_df is not None:
        condition_random_cv_df.to_csv(
            condition_random_cv_path,
            index=False, encoding="utf-8-sig",
        )

    # 5.8 Show key group metrics and significance results.
    print("\nGroup results:")
    print(
        condition_group_df[
            [
                "selection_label",
                "n_channels",
                "n_subjects",
                "bac_mean",
                "bac_ci_low",
                "bac_ci_high",
                "cohen_kappa_mean",
                "cohen_kappa_ci_low",
                "cohen_kappa_ci_high",
                "redundancy_mean",
                "redundancy_ci_low",
                "redundancy_ci_high",
                "bac_delta_vs_all_mean",
                "cohen_kappa_delta_vs_all_mean",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nKcrit for BAC and Cohen's kappa:")
    print(
        pd.concat(
            [condition_bac_critical_df, condition_kappa_critical_df],
            ignore_index=True,
        )[
            [
                "criterion_metric",
                "criterion_threshold",
                "criterion_target",
                "all_n_channels",
                "all_bac_mean",
                "all_cohen_kappa_mean",
                "kcrit",
                "kcrit_selection_label",
                "kcrit_is_all",
                "bac_at_kcrit",
                "cohen_kappa_at_kcrit",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nGroup random-electrode tests:")
    print(
        condition_random_group_test_df[
            [
                "selection_label",
                "n_channels",

                "selected_group_bac_mean",
                "random_group_bac_mean",
                "bac_group_effect_selected_minus_random",
                "bac_group_empirical_p_one_sided",
                "bac_group_fdr_q",
                "bac_group_fdr_reject",

                "selected_group_cohen_kappa_mean",
                "random_group_cohen_kappa_mean",
                "cohen_kappa_group_effect_selected_minus_random",
                "cohen_kappa_group_empirical_p_one_sided",
                "cohen_kappa_group_fdr_q",
                "cohen_kappa_group_fdr_reject",

                "selected_group_redundancy_mean",
                "random_group_redundancy_mean",
                "redundancy_group_effect_random_minus_selected",
                "redundancy_group_empirical_p_one_sided",
                "redundancy_group_fdr_q",
                "redundancy_group_fdr_reject",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


    # 5.9 Add this condition's results to cross-condition lists.
    all_subject_performance.append(condition_subject_df)
    all_cv_scores.append(condition_cv_df)
    all_group_summaries.append(condition_group_df)
    all_bac_critical_summaries.append(condition_bac_critical_df)
    all_kappa_critical_summaries.append(condition_kappa_critical_df)
    all_bac_critical_montages.append(condition_bac_mcrit_df)
    all_kappa_critical_montages.append(condition_kappa_mcrit_df)
    all_random_baseline_raw.append(condition_random_raw_df)
    all_random_baseline_subject_summaries.append(
        condition_random_subject_summary_df
    )
    all_random_baseline_group_tests.append(
        condition_random_group_test_df
    )
    if condition_random_cv_df is not None:
        all_random_baseline_cv_scores.append(condition_random_cv_df)


#%% 6. Combine and save results across all conditions
# With one condition, all_conditions files match single-condition files.


# 6.1 LOSO summaries by subject, condition, and K
all_subject_performance_df = pd.concat(
    all_subject_performance, ignore_index=True,
)

all_subject_performance_df.to_csv(
    LOSO_DIR / "all_conditions_loso_subject_performance.csv",
    index=False, encoding="utf-8-sig",
)

# 6.2 Fold-level CV scores for Top-K and all electrodes
all_cv_scores_df = pd.concat(
    all_cv_scores, ignore_index=True,
)

all_cv_scores_df.to_csv(
    LOSO_DIR / "all_conditions_loso_cv_scores_raw.csv",
    index=False, encoding="utf-8-sig",
)

# 6.3 BAC, kappa, redundancy, and changes from all across subjects
all_group_summaries_df = pd.concat(
    all_group_summaries, ignore_index=True,
)

all_group_summaries_df.to_csv(
    LOSO_DIR / "all_conditions_loso_group_summary.csv",
    index=False, encoding="utf-8-sig",
)


# 6.4 Separate BAC and kappa Kcrit summaries and Mcrit tables
all_bac_critical_summaries_df = pd.concat(
    all_bac_critical_summaries,
    ignore_index=True,
)
all_kappa_critical_summaries_df = pd.concat(
    all_kappa_critical_summaries,
    ignore_index=True,
)
all_bac_critical_montages_df = pd.concat(
    all_bac_critical_montages,
    ignore_index=True,
)
all_kappa_critical_montages_df = pd.concat(
    all_kappa_critical_montages,
    ignore_index=True,
)

all_bac_critical_summaries_df.to_csv(
    LOSO_DIR / "all_conditions_bac_critical_summary.csv",
    index=False, encoding="utf-8-sig",
)
all_kappa_critical_summaries_df.to_csv(
    LOSO_DIR / "all_conditions_cohen_kappa_critical_summary.csv",
    index=False, encoding="utf-8-sig",
)
all_bac_critical_montages_df.to_csv(
    LOSO_DIR / "all_conditions_bac_critical_montage.csv",
    index=False, encoding="utf-8-sig",
)
all_kappa_critical_montages_df.to_csv(
    LOSO_DIR / "all_conditions_cohen_kappa_critical_montage.csv",
    index=False, encoding="utf-8-sig",
)

# 6.5 Raw Random-K results by subject and iteration
all_random_baseline_raw_df = pd.concat(
    all_random_baseline_raw, ignore_index=True,
)

all_random_baseline_raw_df.to_csv(
    LOSO_DIR / "all_conditions_random_electrode_baseline_raw.csv",
    index=False, encoding="utf-8-sig",
)

# 6.6 Subject-level Top-K versus random-baseline comparisons
all_random_baseline_subject_summaries_df = pd.concat(
    all_random_baseline_subject_summaries, ignore_index=True,
)

all_random_baseline_subject_summaries_df.to_csv(
    LOSO_DIR / "all_conditions_random_electrode_subject_summary.csv",
    index=False, encoding="utf-8-sig",
)

# 6.7 Group randomization tests and across-K BH-FDR results
all_random_baseline_group_tests_df = pd.concat(
    all_random_baseline_group_tests, ignore_index=True,
)

all_random_baseline_group_tests_df.to_csv(
    LOSO_DIR / "all_conditions_random_electrode_group_test.csv",
    index=False, encoding="utf-8-sig",
)

# 6.8 Optionally save raw fold-level CV scores for Random-K
if all_random_baseline_cv_scores:
    all_random_baseline_cv_scores_df = pd.concat(
        all_random_baseline_cv_scores, ignore_index=True,
    )

    all_random_baseline_cv_scores_df.to_csv(
        LOSO_DIR / "all_conditions_random_electrode_cv_scores_raw.csv",
        index=False, encoding="utf-8-sig",
    )


# 6.9 Report completion
print("\n" + "=" * 78)
print("LOSO electrode count-performance analysis is complete.")
print("Results directory:", LOSO_DIR.resolve())
