# -*- coding: utf-8 -*-
"""
Step 2: Electrode importance, group summaries, and rank concordance.

Purpose:
    Extract electrode-level features from preprocessed EEG Epochs and
    compute each subject's electrode importance. Summarize results by
    condition, including region-of-interest (ROI) results and rank
    concordance across subjects.

Main workflow:
    1. Extract electrode features (Section 4):
       - Read MNE Epochs by subject and condition.
       - Apply CAR, then extract and standardize LogPower features.
       - Save trial-by-electrode features, labels, and channel Info.

    2. Compute subject-level importance (Section 5):
       - Use mutual information (MI) to assess feature-label links.
       - Build a redundancy matrix from squared Gaussian-rank
         correlations between electrodes.
       - Combine MI and redundancy with Adaptive Graph-based
         Redundancy Minimization (AGRM) to obtain electrode weights.
       - Save raw, AGRM, and final scores and ranks.

    3. Summarize group importance (Section 6):
       - Compute mean and median final ranks and importance scores
         across subjects for each electrode.
       - Derive ``group_rank`` from rounded mean, median, and SD
         final-rank scores in priority order; assign a unique
         ``display_rank`` for presentation and Mcrit ordering.
       - Summarize electrode counts and score sums and means by ROI.

    4. Analyze rank concordance (Section 6):
       - Build a matrix from electrodes shared by all subjects with
         complete final ranks.
       - Convert each subject's ranks to midranks that support ties.
       - Compute Kendall's W, its chi-square approximation, and a
         permutation test.

Input:
    data/2_preprocessed/sub{subject:02d}/
        sub{subject:02d}_{ica_type}_{timewin_name}_{BG_name}-epo.fif

Output:
    results/ML_electrode_selection_current/

    features/
        *_elecfeas.h5
            Electrode-level LogPower features and trial labels.

        *-info.fif
            MNE channel Info matching the feature matrix.

    scores/
        *_results.csv
            Subject-level electrode scores and ranks.

        *_argm.pkl
            Full AGRM result for inspecting solver output.

    ranking_consistency/
        group_*_classic_importance.csv
            Group importance statistics with both rank columns.

        group_*_rank_final_matrix.csv
            Subject-by-shared-electrode final-rank midrank matrix.

        group_*_ROI_summary.csv
            Electrode count and importance sum and mean by ROI.

        group_*_kendalls_w.csv
            Kendall's W, tie correction, chi-square approximation,
            and permutation test results.

Interface:
    Later steps can read subject-level ranks from scores/ and group
    summaries and concordance results from ranking_consistency/.

Notes:
    ``group_rank`` follows rounded mean descending, rounded median
    descending, then rounded SD ascending; complete ties may remain.
    ``display_rank`` is a unique 1..N order used for presentation
    and for the all-subject Mcrit montage. LOSO Top-K uses a separate
    ranking calculated from the other subjects.


Last modified: 2026-10-06.
"""

#%% 1. Show the current working directory
# Input and output paths below are relative to the working directory.

import gc
from itertools import product
from pathlib import Path

print("Current directory:", Path.cwd())


#%% 2. Import third-party packages and project modules
# MNE reads Epochs and channel Info; pandas organizes and exports tables.
# Project modules provide LogPower, feature storage, and scoring tools.

import mne
import pandas as pd

from config.IBCIC2020Track3_config import Config
from utility.ML_decoding_RepeatedCV import LogPowerFeatureTransformer
from utility.electrode_selection import (
    compute_subject_electrode_importance,
    epoch_to_feature,
    load_electrode_features,
    save_electrode_features,
    save_pickle,
    summarize_group_importance,
    load_subject_results_for_condition,
    build_rank_final_matrix,
    compute_kendalls_w_inference,
    summarize_roi_importance,
)


#%% 3. Set experiment parameters

# 3.1 Conditions and random seed
CONFIG = Config()
RANDOM_STATE = CONFIG.random_state
SUB_LIST = CONFIG.sub_list
BG_NAME_LIST = ["Gamma"]
TIMEWIN_NAME_LIST = ["0_2000"]
ICA_TYPE_LIST = ["clean"]


# 3.2 Parallel processing
# Applies to MI estimation, not the outer subject loop.
N_JOBS = 8


# 3.3 Input and output directories
DATA_DIR = Path("./data/2_preprocessed")
OUTPUT_DIR = Path("./results/ML_electrode_selection")
FEATURES_DIR = OUTPUT_DIR / "features"
SCORES_DIR = OUTPUT_DIR / "scores"
CONSISTENCY_DIR = OUTPUT_DIR / "ranking_consistency"

for directory in (
    FEATURES_DIR,
    SCORES_DIR,
    CONSISTENCY_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


# 3.4 Overwrite settings
# If both feature HDF5 and Info FIF exist, False skips extraction.
OVERWRITE_FEATURES = False

# If both score CSV and AGRM pickle exist, False skips scoring.
OVERWRITE_SUBJECT_SCORES = True


# 3.5 Redundancy and mutual information estimates
# Redundancy uses Gaussian-rank correlation; "pearson" is also valid.
REDUNDANCY_METHOD = "gaussian_rank"

# Neighbors used by mutual_info_classif for continuous features.
MI_N_NEIGHBORS = 3


# 3.6 AGRM electrode ranking parameters
# Maximum AGRM outer iterations.
AGRM_OUTER_MAX_ITER = 500

# Scale-protected change threshold for z, lambda, and objective.
# With a denominator floor of 1, small values use an almost absolute
# change threshold.
AGRM_OUTER_TOL = 1e-7

# SLSQP solving and result acceptance.
# With lambda fixed, SLSQP solves the convex quadratic program in Eq. 8.
AGRM_SLSQP_MAX_ITER = 5000
AGRM_SLSQP_FTOL = 1e-12

# Also check KKT conditions and constraint feasibility independently.
AGRM_KKT_TOL = 1e-6
AGRM_CONSTRAINT_TOL = 1e-9


# 3.7 Kendall's W permutation test
# Each permutation independently shuffles electrode ranks per subject.
KENDALL_N_PERMUTATIONS = 10000

#%% 4. Extract electrode LogPower features by subject and condition

# The Cartesian product of subject, ICA type, time window, and band
# identifies separate MNE Epochs files. Each input produces:
#
# 1. HDF5 with a trial-by-electrode feature matrix X and labels y.
# 2. MNE Info preserving channel names in X column order.

for sub_i, ica_type, timewin_name, BG_name in product(
    SUB_LIST,
    ICA_TYPE_LIST,
    TIMEWIN_NAME_LIST,
    BG_NAME_LIST,
):

    # 4.1 Use one condition name for the input and all outputs.
    condition_name = f"sub{sub_i:02d}_{ica_type}_{timewin_name}_{BG_name}"

    # 4.2 Find this subject's condition file under subXX/.
    input_path = DATA_DIR / f"sub{sub_i:02d}" / f"{condition_name}-epo.fif"

    # 4.3 Save features and Info separately for later stages.
    feature_path = FEATURES_DIR / f"{condition_name}_elecfeas.h5"

    info_path = FEATURES_DIR / f"{condition_name}-info.fif"

    # 4.4 Reuse outputs only when both exist and overwrite is disabled.
    # If either is missing, regenerate both from the Epochs file.
    if (
        feature_path.exists()
        and info_path.exists()
        and not OVERWRITE_FEATURES
    ):
        print(f"Skipping existing features: {feature_path.name}")
        continue

    # 4.5 Check input only when extraction is needed; stop if missing.
    if not input_path.exists():
        raise FileNotFoundError(f"Epochs file does not exist: {input_path}")

    print(f"Extracting electrode features: {condition_name}")

    # 4.6 Read MNE Epochs; preload=False defers loading data.
    epochs = mne.read_epochs(input_path, preload=False, verbose="ERROR",)

    # 4.7 Keep all electrodes with selected_channels=None. Apply CAR
    # before feature extraction with is_car=True. The helper extracts
    # and standardizes LogPower by column, checks one column per channel,
    # and returns X, labels y, and Info.
    electrode_features, y, info = epoch_to_feature(
        epoch=epochs,
        feature_transformer=LogPowerFeatureTransformer,
        selected_channels=None,
        is_car=True,
    )

    # 4.8 Save features and trial labels; the skip check is complete.
    save_electrode_features(
        path=feature_path,
        X=electrode_features,
        y=y,
        overwrite=True,
    )

    # 4.9 Save Info so Section 5 can map X columns to electrodes.
    mne.io.write_info(fname=info_path, info=info, overwrite=True,)

    # 4.10 Remove temporary data for this combination to limit memory.
    del epochs, electrode_features, y, info,

    # Collect unreferenced Python objects.
    gc.collect()


#%% 5. Compute electrode importance by subject and condition
# Use features and Info saved in Section 4; do not reload Epochs.
#
# Per-subject workflow:
#
# 1. Read electrode LogPower features and trial labels.
# 2. Read MNE Info matching feature column order.
# 3. Estimate MI between each electrode and class labels.
# 4. Build redundancy from squared Gaussian-rank correlations.
# 5. Combine relevance and redundancy with AGRM.
# 6. Generate final electrode scores and ranks.
# 7. Save the full AGRM result and per-subject score table.

for sub_i, ica_type, timewin_name, BG_name in product(
    SUB_LIST,
    ICA_TYPE_LIST,
    TIMEWIN_NAME_LIST,
    BG_NAME_LIST,
):

    # 5.1 Match feature and score files using the Section 4 name.
    condition_name = f"sub{sub_i:02d}_{ica_type}_{timewin_name}_{BG_name}"

    # 5.2 Inputs are feature HDF5 and Info FIF; outputs are AGRM and CSV.
    # Electrode LogPower features saved in Section 4.
    feature_path = FEATURES_DIR / f"{condition_name}_elecfeas.h5"

    # MNE Info matching the feature matrix column order.
    info_path = FEATURES_DIR / f"{condition_name}-info.fif"

    # Pickle the full AGRM result for weights and convergence details.
    agrm_path = SCORES_DIR / f"{condition_name}_agrm.pkl"

    # Save each electrode's score and rank for this subject.
    result_path = SCORES_DIR / f"{condition_name}_results.csv"

    # 5.3 Skip only if both outputs exist and overwrite is disabled.
    # With OVERWRITE_SUBJECT_SCORES=True, this branch is not taken.
    if (
        result_path.exists()
        and agrm_path.exists()
        and not OVERWRITE_SUBJECT_SCORES
    ):
        print(f"Skipping existing subject scores: {result_path.name}")
        continue

    print(f"Computing subject electrode scores: {condition_name}")

    # 5.4 Read this subject's features, labels, and channel Info.
    X, y = load_electrode_features(feature_path)

    # Info ch_names matches X columns, keeping scores aligned to names.
    info = mne.io.read_info(info_path, verbose="ERROR",)

    # 5.5 Compute MI, redundancy, AGRM weights, and final ranks.
    # Calculation steps:
    #
    # 1. Use mutual_info_classif for raw MI scores per electrode.
    #
    # 2. Build redundancy from squared Gaussian-rank correlations:
    #
    #    Rank each electrode's values across trials, map ranks to
    #    standard-normal quantiles, then square correlations:
    #
    #    A[i, j] = Corr(GR(X[:, i]), GR(X[:, j]))²
    #
    # 3. Feed raw MI scores and redundancy into AGRM.
    #
    # 4. AGRM preserves class relevance while reducing redundant weights.
    #
    # 5. Generate raw MI ranks, AGRM ranks with ties, and unique final
    #    ranks that break AGRM ties using raw MI.
    #
    # subject_result:
    #     One score-table row per electrode.
    #
    # agrm_result:
    #     Full AGRM output for inspecting results and convergence.
    subject_result, agrm_result = compute_subject_electrode_importance(
        X=X,
        y=y,
        ch_names=info.ch_names,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        n_neighbors=MI_N_NEIGHBORS,
        redundancy_method=REDUNDANCY_METHOD,
        outer_max_iter=AGRM_OUTER_MAX_ITER,
        outer_tol=AGRM_OUTER_TOL,
        slsqp_max_iter=AGRM_SLSQP_MAX_ITER,
        slsqp_ftol=AGRM_SLSQP_FTOL,
        kkt_tol=AGRM_KKT_TOL,
        constraint_tol=AGRM_CONSTRAINT_TOL,
    )

    # 5.6 Add subject and condition columns for Section 6 merging.
    subject_result.insert(0, "subject", sub_i,)
    subject_result.insert(1, "ica_type", ica_type,)
    subject_result.insert(2, "timewin_name", timewin_name,)
    subject_result.insert(3, "BG_name", BG_name,)

    # 5.7 Save full AGRM output; Section 6 reads only the score CSV.
    save_pickle(data=agrm_result, path=agrm_path,)

    # 5.8 Save one score-table row per electrode for this subject.
    # The CSV typically contains:
    #
    # - ch_names: electrode name;
    # - score_raw: raw MI score;
    # - score_prepared: normalized MI score;
    # - score_agrm: final AGRM score;
    # - rank_raw: MI rank;
    # - rank_agrm: AGRM rank, possibly a tied midrank;
    # - rank_final: unique final rank, lower means more important;
    # - rank_final_score: importance score derived from final rank.
    subject_result.to_csv(result_path, index=False, encoding="utf-8-sig",)

    # 5.9 Release temporary data for this subject.
    del X, y, info, subject_result, agrm_result,

    # Collect unreferenced Python objects.
    gc.collect()


#%% 6. Group importance, ROI summaries, and Kendall's W by condition
# Outputs for each condition:
#
# 1. group_xxx_classic_importance.csv
#    Final ranks, importance scores, and subject counts by electrode,
#    with group_rank allowing ties and display_rank for presentation.
#
# 2. group_xxx_rank_final_matrix.csv
#    Subject-by-shared-electrode midrank matrix for Kendall's W.
#
# 3. group_xxx_ROI_summary.csv
#    Electrode count and importance sum and mean by ROI.
#
# 4. group_xxx_kendalls_w.csv
#    Overall W, tie correction, chi-square approximation, and
#    permutation p-value.

# Iterate over conditions, reading every subject's score CSV in each.
for ica_type, timewin_name, BG_name in product(
    ICA_TYPE_LIST,
    TIMEWIN_NAME_LIST,
    BG_NAME_LIST,
):
    # Omit subject ID from the name to match all subject results.
    condition_name = f"{ica_type}_{timewin_name}_{BG_name}"

    print("\n" + "=" * 70)
    print(f"Group rank concordance analysis: {condition_name}")

    # 6.1 Read each subject's Section 5 CSV, validate required columns
    # and unique subject-electrode pairs, then concatenate the rows.
    all_results = load_subject_results_for_condition(
        scores_dir=SCORES_DIR,
        sub_list=SUB_LIST,
        condition_name=condition_name,
    )

    # 6.2 Aggregate final-rank scores by electrode across subjects.
    # group_rank compares rounded mean descending, rounded median
    # descending, then rounded SD ascending. Complete ties use
    # average occupied ranks.
    # The concordance matrix is filtered separately.
    classic_summary = summarize_group_importance(
        all_results=all_results,
        subject_column="subject",
        electrode_column="ch_names",
    )

    # Add condition columns so the CSV identifies its source.
    classic_summary.insert(0, "ica_type", ica_type,)
    classic_summary.insert(1, "timewin_name", timewin_name,)
    classic_summary.insert(2, "BG_name", BG_name,)

    # summarize_group_importance has already applied the three-key
    # order and used ch_names only for a complete tie.
    # display_rank is the unique display and all-subject Mcrit order.
    # LOSO Top-K uses its own training-subject ranking.
    classic_summary["display_rank"] = range(
        1, len(classic_summary) + 1
    )
    
    # Save all electrodes and group statistics without Top-K filtering.
    classic_summary_path = (
        CONSISTENCY_DIR
        / f"group_{condition_name}_classic_importance.csv"
    )
 
    classic_summary.to_csv(
        classic_summary_path,
        index=False, encoding="utf-8-sig",
    )

    # 6.3 Pivot long-form results to a subject-by-electrode matrix.
    # Keep only shared electrodes with complete rank_final values,
    # then convert each subject's ranks to midranks for ties.
    # This matrix may have fewer electrodes than the group summary.
    rank_final_matrix = build_rank_final_matrix(
        all_results,
        subject_column="subject",
        electrode_column="ch_names",
        rank_column="rank_final",
    )


    print("Number of subjects:", rank_final_matrix.shape[0],)
    print("Number of shared electrodes:", rank_final_matrix.shape[1],)

    # Save the matrix with subject IDs for the Kendall's W analysis.
    rank_matrix_path = (
        CONSISTENCY_DIR
        / f"group_{condition_name}_rank_final_matrix.csv"
    )

    rank_final_matrix.to_csv(rank_matrix_path, encoding="utf-8-sig",)
    
    # 6.4 Summarize ROIs using mean group final-rank scores.
    # The helper maps electrodes to ROIs and returns two tables:
    # roi_summary has count, score sum, and mean by ROI; roi_detail
    # has electrode-level ROI labels. Save only the summary here.
    roi_summary, roi_detail = summarize_roi_importance(
        classic_summary,
        score_column="mean_rank_final_score"
    )
    
    # ROI statistics include electrodes in classic_summary, possibly
    # including ones absent from the shared Kendall matrix.
    roi_path = (
        CONSISTENCY_DIR
        /f"group_{condition_name}_ROI_summary.csv"
    )
    
    roi_summary.to_csv(roi_path, index=False, encoding="utf-8-sig")

    # 6.5 Kendall's W measures rank concordance across subjects.
    # W closer to 1 means greater agreement. The helper accounts for
    # ties and computes a chi-square approximate p-value. It also
    # permutes ranks independently within each subject to estimate
    # the p-value under no common ranking. random_state makes this
    # sequence reproducible for the same input and parameters.
    kendall_result = compute_kendalls_w_inference(
        rank_matrix=rank_final_matrix,
        n_permutations=KENDALL_N_PERMUTATIONS,
        random_state=RANDOM_STATE,
    )
    
    # Add a condition column to the single-row result for comparison.
    kendall_summary = pd.DataFrame([kendall_result])

    kendall_summary.insert(0, "condition", condition_name)

    kendall_path = (
        CONSISTENCY_DIR
        / f"group_{condition_name}_kendalls_w.csv"
    )

    kendall_summary.to_csv(kendall_path, index=False, encoding="utf-8-sig",)

    # 6.6 Preview the top ten group electrodes and Kendall result.
    print("\nGroup electrode importance:")

    print(
        classic_summary[
            [
                "ch_names",
                "mean_rank_final",
                "median_rank_final",
                "mean_rank_final_score",
                "median_rank_final_score",
                "std_rank_final_score",
                "n_subjects",
                "group_rank",
                "display_rank",
            ]
        ].head(10).round(4).to_string(index=False)
    )

    print("\nKendall's W:")
    print(kendall_summary.round(6).to_string(index=False))
    print("\nSaved:")
    print(f"  Group importance: {classic_summary_path}")
    print(f"  Rank matrix: {rank_matrix_path}")
    print(f"  ROI summary: {roi_path}")
    print(f"  Kendall's W: {kendall_path}")

    # 6.7 Release temporary data before the next condition.
    del (
        all_results,
        classic_summary,
        rank_final_matrix,
        kendall_result,
        kendall_summary,

    )

    gc.collect()

print("\nGroup importance, ROI summaries, and Kendall's W are complete.")
