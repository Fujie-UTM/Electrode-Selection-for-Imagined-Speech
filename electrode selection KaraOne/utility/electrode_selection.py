# -*- coding: utf-8 -*-
"""Tools for EEG electrode importance, AGRM selection, and group statistics.

Last modified: 2026-10-06
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings
from pathlib import Path
import pickle
from typing import (
    Any, Callable, Dict, Literal, Optional, Sequence, Tuple, Union, List
    )

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.stats import rankdata

from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from functools import partial

PathLike = Union[str, Path]

# Round mean, median, and SD only for ranking and tie comparison.
# Exported statistics retain their original precision.
RANK_SORT_DECIMALS = 4

__all__ = [
    # File I/O
    "PathLike",
    "save_pickle",
    "load_pickle",
    "save_electrode_features",
    "load_electrode_features",

    # EEG feature extraction
    "epoch_to_array",
    "epoch_to_feature",

    # AGRM and redundancy calculations
    "prepare_feature_score",
    "construct_redundancy_matrix",
    "construct_gaussian_rank_redundancy_matrix",
    "calculate_redundancy",
    "calculate_redundancy_by_method",
    "project_to_probability_simplex",
    "quadratic_problem_scale",
    "quadratic_projected_gradient_residual",
    "solve_problem8_slsqp",
    "AGRMResult",
    "agrm",

    # Single-subject electrode ranking
    "feature_selection_agrm_wrapper",
    "rank_array",
    "rank_array_with_ties",
    "rank_by_primary_then_secondary",
    "rank_to_importance_score",
    "compute_subject_electrode_importance",

    # Group-level electrode ranking
    "build_subject_electrode_matrix",
    "summarize_group_importance",
    "load_subject_results_for_condition",
    "build_rank_final_matrix",

    # ROI and ranking agreement
    "classify_eeg_region",
    "summarize_roi_importance",
    "prepare_kendall_rank_matrix",
    "compute_kendalls_w_from_average_ranks",
    "compute_kendalls_w_inference",
]
#%% 1. Input/output utilities

def save_pickle(
    data: Any,
    path: PathLike,
    *,
    make_dirs: bool = True,
    overwrite: bool = True,
    suffix: str = ".pkl",
) -> Path:
    """Serialize a Python object to a pickle file.

    Append ``suffix`` if the path has no suffix. Check the parent directory
    before saving, and honor the directory creation and overwrite options.

    Args:
        data: Python object to save.
        path: Destination path, as a string or Path.
        make_dirs: Whether to create a missing parent directory.
        overwrite: Whether to replace an existing file.
        suffix: Suffix added if the path has none. Defaults to ``".pkl"``.

    Returns:
        The actual ``Path`` used, retaining a relative path if supplied.

    Raises:
        FileNotFoundError: If the parent is missing and ``make_dirs=False``.
        NotADirectoryError: If the parent path is not a directory.
        FileExistsError: If the file exists and ``overwrite=False``.
        OSError: If directory creation or file writing fails.
    """
    path = Path(path)

    if path.suffix == "":
        path = path.with_suffix(suffix)

    parent = path.parent
    if not parent.exists():
        if make_dirs:
            parent.mkdir(parents=True, exist_ok=True)
        else:
            raise FileNotFoundError(f"Parent directory does not exist: {parent}")

    if not parent.is_dir():
        raise NotADirectoryError(f"Parent path is not a directory: {parent}")

    if path.exists() and not overwrite:
        raise FileExistsError(f"File exists and overwrite=False: {path}")

    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    return path


def load_pickle(
    path: PathLike,
    *,
    suffix: str = ".pkl",
    check_suffix: bool = False,
) -> Any:
    """Load a Python object from a pickle file.

    Append ``suffix`` if the path has none. If ``check_suffix=True``,
    require the file's suffix to match ``suffix`` exactly.

    Args:
        path: Pickle file path, as a string or Path.
        suffix: Suffix added if the path has none. Defaults to ``".pkl"``.
        check_suffix: Whether to require the specified file suffix.

    Returns:
        The deserialized Python object.

    Raises:
        FileNotFoundError: If the resolved path does not exist.
        IsADirectoryError: If the path is not a regular file.
        ValueError: If suffix checking is enabled and suffixes differ.
        OSError: If opening or reading the file fails.
        pickle.UnpicklingError: If the contents are not valid pickle data.
    """
    path = Path(path)

    if path.suffix == "":
        path = path.with_suffix(suffix)

    if not path.exists():
        raise FileNotFoundError(f"File does not exist: {path}")

    if not path.is_file():
        raise IsADirectoryError(f"Path is not a file: {path}")

    if check_suffix and path.suffix != suffix:
        raise ValueError(
            f"Expected suffix {suffix}, found {path.suffix}: {path}"
        )

    with open(path, "rb") as f:
        data = pickle.load(f)

    return data


def save_electrode_features(
    path: PathLike,
    X: np.ndarray,
    y: np.ndarray,
    *,
    overwrite: bool = True,
) -> Path:
    """Save electrode features and labels in a gzip-compressed HDF5 file.

    Store inputs as datasets ``"X"`` and ``"y"``. Create missing parent
    directories, but do not validate array shapes or add a file suffix.

    Args:
        path: Output file path.
        X: Feature data, usually a two-dimensional matrix.
        y: Label data, usually a one-dimensional array.
        overwrite: Whether to replace an existing file.

    Returns:
        The actual ``Path`` used.

    Raises:
        FileExistsError: If the file exists and ``overwrite=False``.
        OSError: If directory creation or HDF5 writing fails.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not overwrite:
        raise FileExistsError(f"File already exists: {output_path}")

    with h5py.File(output_path, "w") as file:
        file.create_dataset("X", data=np.asarray(X), compression="gzip")
        file.create_dataset("y", data=np.asarray(y), compression="gzip")

    return output_path


def load_electrode_features(
    path: PathLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Load electrode features and labels from an HDF5 file.

    Load datasets ``"X"`` and ``"y"`` as NumPy arrays. No file suffix
    is added automatically.

    Args:
        path: HDF5 file path containing ``"X"`` and ``"y"``.

    Returns:
        ``(X, y)`` containing the feature and label arrays.

    Raises:
        FileNotFoundError: If the specified path does not exist.
        KeyError: If dataset ``"X"`` or ``"y"`` is missing.
        OSError: If the file cannot be opened or read as HDF5.
    """

    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Feature file does not exist: {input_path}")

    with h5py.File(input_path, "r") as file:
        X = file["X"][:]
        y = file["y"][:]

    return X, y

#%% 2. EEG feature extraction

def epoch_to_array(epoch: Any) -> tuple[np.ndarray, np.ndarray, Any]:
    """Convert MNE Epochs to NumPy data, labels, and Info.

    Args:
        epoch: MNE Epochs object.

    Returns:
        ``(X, y, info)``. ``X`` usually has shape ``(n_epochs,
        n_channels, n_times)`` and is in microvolts. ``y`` contains
        event labels; ``info`` contains MNE channel metadata.
    """
    X = epoch.get_data(copy=True, units="uV").astype(np.float64)
    y = epoch.events[:, -1].astype(np.int32)
    return X, y, epoch.info


def epoch_to_feature(
    epoch: Any,
    feature_transformer: Callable[[], Any] | Any,
    selected_channels: Optional[Sequence[str]] = None,
    is_car: bool = False,
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Convert EEG Epochs to standardized electrode-level features.

    Args:
        epoch: MNE Epochs object.
        feature_transformer: Transformer class, factory, or instance.
            This project passes ``LogPowerFeatureTransformer``.
        selected_channels: Electrode names to keep; ``None`` keeps all.
        is_car: Whether to apply common average reference first.

    Returns:
        ``(features, y, info)``. The feature matrix has one row per
        trial and one column per electrode feature.

    Raises:
        ValueError: If features are not 2D or their count differs from
            the channel count.
    """
    if selected_channels is None:
        epochs_selected = epoch.copy()
    else:
        epochs_selected = epoch.copy().pick(list(selected_channels))

    if is_car:
        epochs_selected = (
            epochs_selected.load_data().set_eeg_reference(
                ref_channels="average", projection=False,
            )
        )

    X, y, info = epoch_to_array(epochs_selected)
    transformer = (
        feature_transformer()
        if callable(feature_transformer)
        else feature_transformer
    )
    pipeline = make_pipeline(
        transformer,
        StandardScaler(with_mean=True, with_std=True),
    )
    features = np.asarray(pipeline.fit_transform(X=X), dtype=float)

    if features.ndim != 2:
        raise ValueError(
            f"Transformed features must be 2D; got shape {features.shape}."
        )
    if features.shape[1] != len(info.ch_names):
        raise ValueError(
            "This workflow requires one feature per electrode, but the "
            "feature and channel counts differ: "
            f"features={features.shape[1]}, channels={len(info.ch_names)}."
        )
    if not np.isfinite(features).all():
        raise ValueError("Feature matrix contains NaN or Inf.")

    return features, y, info


#%% 3. Core AGRM calculations
# Reference [1]: F. Nie, S. Yang, R. Zhang, and X. Li,
# "A general framework for
# auto-weighted feature selection via global redundancy minimization," 
# IEEE Transactions on Image Processing, vol. 28, no. 5, pp. 2428-2438, 2018.
# Solve AGRM Eq. (8) with SciPy SLSQP instead of ALM for stability.


def _as_1d_float(x: np.ndarray, name: str = "array") -> np.ndarray:
    """Convert input to a one-dimensional float ndarray."""
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf.")
    return arr


def prepare_feature_score(
    s: np.ndarray,
    score_direction: str = "higher",
    normalize: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Convert raw feature scores to AGRM direction and scale.

    AGRM uses ``z.T @ s`` for the weighted feature score, so larger
    values of ``s`` must indicate greater importance.

    For ``score_direction="lower"``, transform using
    ``s'_i = max(s) - s_i``. If ``normalize=True``, divide by the sum
    of transformed scores. For ``"higher"``, use the original scores.

    Args:
        s: Raw feature score vector.
        score_direction: ``"higher"`` means larger is more important;
            ``"lower"`` means smaller is more important.
        normalize: Whether to divide transformed scores by their sum.
        eps: Minimum allowed score sum for normalization.

    Returns:
        One-dimensional scores after direction conversion and optional
        normalization.

    Raises:
        ValueError: If the direction is invalid or the score sum is at
            or below ``eps`` when normalizing.
    """
    # Convert input to a one-dimensional float array.
    s = _as_1d_float(s, "s")

    # Accept only the two explicit score directions.
    if score_direction not in {"higher", "lower"}:
        raise ValueError('score_direction must be "higher" or "lower".')

    if score_direction == "lower":
        # Invert scores so smaller original values become larger.
        s = np.max(s) - s

    if normalize:
        # Sum the scores after direction conversion.
        total = np.sum(s)

        # A nonpositive or very small sum prevents normalization.
        if total <= eps:
            raise ValueError(
                "AGRM ranking is undefined when all feature scores are "
                "zero or their sum is nonpositive."
            )

        # Positive scaling preserves score order.
        s = s / total

    return s


def construct_redundancy_matrix(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Construct redundancy matrix A from the AGRM paper.

    In the paper, centered features are ``f_i = H_n X(i)``. Equation
    (3) gives ``B = D F^T F D = (F D)^T (F D)``; equation (2) gives
    ``A_{i,j} = B_{i,j}^2``. Thus ``A = B ◦ B``, where ``◦`` is the
    Hadamard product.

    Args:
        X: Data matrix of shape ``(n_samples, n_features)``.

    Returns:
        Nonnegative redundancy matrix ``A`` of shape ``(d, d)``.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2D with shape (n_samples, n_features).")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or Inf.")

    # F = H_n X centers each feature column.
    F = X - np.mean(X, axis=0, keepdims=True)

    # Normalize columns directly instead of constructing diagonal D.
    norm_f = np.linalg.norm(F, axis=0)
    safe_norm_f = np.where(norm_f > eps, norm_f, 1.0)
    FD = F / safe_norm_f

    # Set centered zero-variance features to zero to avoid roundoff.
    FD[:, norm_f <= eps] = 0.0

    # Equation (3): B = (FD)^T (FD), the cosine similarity matrix.
    B = FD.T @ FD
    B = np.clip(B, -1.0, 1.0)

    # Equation (2): A = B ◦ B measures squared cosine similarity.
    A = B * B

    # Symmetrize to reduce floating-point error.
    A = 0.5 * (A + A.T)
    return A


def construct_gaussian_rank_redundancy_matrix(
    X: np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Build AGRM redundancy matrix ``A`` via Gaussian rank correlation.

    This follows Gaussian copula or normal-score correlation:

    1. Rank-transform each feature across samples.
    2. Convert ranks to standard-normal Gaussian scores.
    3. Compute Pearson correlations between Gaussian scores.
    4. Square correlations to obtain the AGRM redundancy matrix.

    Formally:
    Z_i = Phi^{-1}(rank(X_i)/(n+1))
    B = corr(Z)
    A = B ◦ B

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_features)
        Rows are trials; columns are electrodes or features.
    eps : float
        Relative threshold for constant or nearly constant features.

    Returns
    -------
    A : ndarray
        AGRM redundancy matrix of squared Gaussian rank correlations.
    """
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be 2D with shape (n_samples, n_features).")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or Inf.")

    n_samples, n_features = X.shape
    if n_samples < 3:
        raise ValueError("Gaussian rank correlation needs at least 3 samples.")
    if n_features < 1:
        raise ValueError("X must contain at least one feature.")

    feature_ranges = np.ptp(X, axis=0)
    feature_scales = np.maximum(np.max(np.abs(X), axis=0), 1.0)
    constant_mask = feature_ranges <= eps * feature_scales
    if np.any(constant_mask):
        constant_indices = np.flatnonzero(constant_mask).tolist()
        raise ValueError(
            "X contains constant or nearly constant features, so valid "
            "Gaussian rank correlation cannot be computed. Indices: "
            f"{constant_indices}"
        )

    # Step 1: Rank-transform each feature independently.
    ranked_X = np.apply_along_axis(
        rankdata,
        axis=0,
        arr=X,
        method="average",
    )

    # Step 2: Map normalized ranks to standard-normal scores.
    gaussian_X = stats.norm.ppf(ranked_X / (n_samples + 1.0))

    # Step 3: Center and normalize so dot products equal correlations.
    gaussian_X = gaussian_X - np.mean(gaussian_X, axis=0, keepdims=True,)

    norms = np.linalg.norm(gaussian_X, axis=0)
    if np.any(norms <= eps):
        invalid_indices = np.flatnonzero(norms <= eps).tolist()
        raise ValueError(
            "Zero-variance features remain after normal-score "
            "transformation. Indices: "
            f"{invalid_indices}"
        )
    gaussian_normalized = gaussian_X / norms

    # B is the Gaussian rank correlation matrix.
    B = gaussian_normalized.T @ gaussian_normalized
    B = 0.5 * (B + B.T)
    if np.max(np.abs(B)) > 1.0 + 1e-10:
        raise RuntimeError("Gaussian rank correlation is outside [-1, 1].")
    B = np.clip(B, -1.0, 1.0)
    np.fill_diagonal(B, 1.0)

    # AGRM uses squared correlations for its redundancy matrix.
    A = B * B
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 1.0)

    minimum_eigenvalue = float(np.linalg.eigvalsh(A)[0])
    if minimum_eigenvalue < -1e-10:
        raise RuntimeError(
            "Squared Gaussian rank correlation matrix is not positive "
            f"semidefinite; minimum eigenvalue: {minimum_eigenvalue:.6e}."
        )

    return A


def calculate_redundancy(
    redundancy_matrix: np.ndarray,
    selected_indices: Optional[Sequence[int]] = None,
    *,
    single_feature_value: float = 0.0,
) -> float:
    """Calculate mean pairwise redundancy for selected electrodes.

    The matrix contains squared cosine similarities. Average the
    off-diagonal entries of selected set G:

        Redundancy(G) = sum(A[i, j], i != j) / (m * (m - 1))

    Here ``m`` is the number of selected electrodes. The numerator
    includes both ordered pairs ``(i, j)`` and ``(j, i)``.

    Args:
        redundancy_matrix: Redundancy matrix for all candidates,
            with shape ``(d, d)``.
        selected_indices: Electrode indices to evaluate; None selects all.
        single_feature_value: Return value for one electrode; default 0.0.

    Returns:
        Mean pairwise redundancy; smaller means less internal redundancy.

    Raises:
        ValueError: If the matrix is not finite and square, or indices
            are empty, repeated, or out of bounds.
    """
    # Convert input to a float matrix for validation and calculation.
    matrix = np.asarray(redundancy_matrix, dtype=float)

    # Rows and columns of the square matrix refer to the same electrodes.
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("redundancy_matrix must be a 2D square matrix.")

    # Reject a matrix containing NaN or infinity.
    if not np.isfinite(matrix).all():
        raise ValueError("redundancy_matrix contains NaN or Inf.")

    # Matrix size equals the number of candidate electrodes.
    n_features = matrix.shape[0]

    # Select all electrodes when indices are unspecified.
    if selected_indices is None:
        indices = np.arange(n_features, dtype=int)
    else:
        # Convert the supplied indices to a one-dimensional integer array.
        indices = np.asarray(selected_indices, dtype=int).reshape(-1)

    # Select at least one electrode.
    if indices.size == 0:
        raise ValueError("selected_indices cannot be empty.")

    # Repeated indices would count the same electrode more than once.
    if np.unique(indices).size != indices.size:
        raise ValueError("selected_indices cannot contain duplicates.")

    # Every index must refer to an electrode in the matrix.
    if np.any(indices < 0) or np.any(indices >= n_features):
        raise ValueError("selected_indices contains out-of-range indices.")

    # Count selected electrodes.
    m = indices.size

    # One electrode has no pair; return the configured value.
    if m == 1:
        return float(single_feature_value)

    # Extract selected rows and columns as an m-by-m submatrix.
    subset = matrix[np.ix_(indices, indices)]

    # Subtract the diagonal to exclude self-similarity.
    off_diagonal_sum = float(subset.sum() - np.trace(subset))

    # There are m * (m - 1) ordered off-diagonal pairs.
    return off_diagonal_sum / float(m * (m - 1))


def calculate_redundancy_by_method(
    X: np.ndarray,
    redundancy_method: str = "gaussian_rank",
    *,
    output: str = "scalar",
    eps: float = 1e-12,
):
    """Compute electrode redundancy by method and choose output form.

    Each row of X is an observation and each column an electrode feature.
    Build the redundancy matrix, then average off-diagonal entries when
    a scalar result is requested.

    Args:
        X: Feature matrix of shape ``(n_samples, n_features)``.
        redundancy_method: ``"pearson"`` or ``"gaussian_rank"``;
            defaults to ``"gaussian_rank"``.
        output: ``"scalar"`` for mean redundancy, ``"matrix"`` for
            the matrix, or ``"both"`` for a pair.
        eps: Numerical tolerance passed to the matrix builder.

    Returns:
        Mean redundancy, redundancy matrix, or both, based on ``output``.

    Raises:
        ValueError: If X is not finite and 2D, or a method or output
            form is unsupported.
    """
    # Convert features to a float array.
    X = np.asarray(X, dtype=float)

    # Each row is an observation; each column is an electrode feature.
    if X.ndim != 2:
        raise ValueError("X must be a 2D matrix.")

    # Redundancy calculation requires finite feature values.
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or Inf.")

    # Strip and lowercase the method name.
    method = str(redundancy_method).strip().lower()

    # Build the redundancy matrix with Pearson correlation.
    if method == "pearson":
        matrix = construct_redundancy_matrix(X, eps=eps)

    # Build the redundancy matrix with Gaussian rank correlation.
    elif method == "gaussian_rank":
        matrix = construct_gaussian_rank_redundancy_matrix(X, eps=eps)

    # Reject unsupported redundancy methods.
    else:
        raise ValueError(
            'redundancy_method must be "pearson" or "gaussian_rank".'
        )

    # Ignore case for output type, but retain surrounding whitespace.
    output = str(output).lower()

    # Return the matrix directly without computing the mean.
    if output == "matrix":
        return matrix

    # Compute mean pairwise redundancy across all electrodes.
    redundancy = float(calculate_redundancy(matrix))

    # Return a scalar when only the mean is needed.
    if output == "scalar":
        return redundancy

    # Return both results as a tuple when requested.
    if output == "both":
        return redundancy, matrix

    # All other output forms are invalid.
    raise ValueError('output must be "scalar", "matrix", or "both".')


def project_to_probability_simplex(vector: np.ndarray) -> np.ndarray:
    """Project a vector onto the probability simplex.

    Find the closest z in Euclidean distance subject to ``sum(z) = 1``
    and ``z >= 0``. This does not solve AGRM Eq. (8); it supplies feasible
    starts, corrects floating-point constraint errors, and supports a
    projected-gradient KKT residual.

    Args:
        vector: Vector to project, converted to a finite 1D float array.

    Returns:
        Nonnegative 1D array summing to 1 within floating-point precision.

    Raises:
        ValueError: If the input is empty or contains NaN or Inf.
        RuntimeError: If no active set is valid or projection fails.
    """
    # Convert to a nonempty, finite 1D float array.
    vector = _as_1d_float(vector, "vector")

    # Count vector components.
    n_features = vector.size

    # Sort descending to identify positive projected components.
    sorted_vector = np.sort(vector)[::-1]

    # For each candidate active set, sum its top k values minus 1.
    cumulative_sum = np.cumsum(sorted_vector) - 1.0

    # Candidate active-set sizes range from 1 to n_features.
    indices = np.arange(1, n_features + 1)

    # An active set is valid if its kth value exceeds its threshold.
    active_mask = sorted_vector - cumulative_sum / indices > 0.0

    # At least one active set should be valid.
    if not np.any(active_mask):
        raise RuntimeError("Simplex projection found no valid active set.")

    # Use the largest valid active set to determine the common threshold.
    active_count = int(indices[active_mask][-1])
    threshold = cumulative_sum[active_count - 1] / active_count

    # Subtract the threshold and clip negative values to zero.
    projected = np.maximum(vector - threshold, 0.0)

    # Check that projected values have a finite, positive sum.
    projected_sum = float(np.sum(projected))
    if not np.isfinite(projected_sum) or projected_sum <= 0.0:
        raise RuntimeError("Simplex projection produced an invalid result.")

    # Normalize to reduce floating-point error in the sum.
    projected /= projected_sum

    # Return a simplex projection with the input's dimensions.
    return projected


def _simplex_feasibility_residual(z: np.ndarray) -> float:
    """Measure the maximum violation of probability-simplex constraints.

    Simplex components must be nonnegative and sum to 1. Return the
    larger violation of these two requirements.

    Args:
        z: Vector to check, converted to a finite 1D float array.

    Returns:
        Nonnegative residual; zero means both constraints are satisfied.

    Raises:
        ValueError: If z is empty or contains NaN or Inf.
    """
    # Convert to a nonempty, finite 1D float array.
    z = _as_1d_float(z, "z")

    # Compare the sum-to-one error with the most negative component.
    # Return the larger constraint violation.
    return float(
        max(
            abs(float(np.sum(z)) - 1.0),
            max(0.0, -float(np.min(z))),
        )
    )


def quadratic_problem_scale(
    C: np.ndarray,
    s: np.ndarray,
) -> float:
    """Calculate a scale factor for the quadratic objective.

    Scaling both quadratic and linear terms by the same positive value
    preserves the optimum. This makes SLSQP stopping tolerance and KKT
    residuals more comparable across subjects and lambda values.

    Args:
        C: Quadratic-term matrix.
        s: Linear-term vector.

    Returns:
        Maximum of the spectral norm of C, infinity norm of s, and
        smallest positive normal float. It is positive for valid inputs.
    """
    # The spectral norm measures the scale of the quadratic term.
    quadratic_scale = float(np.linalg.norm(C, ord=2))

    # The infinity norm is the largest absolute component of s.
    linear_scale = float(np.linalg.norm(s, ord=np.inf))

    # Set a positive floor so the scale factor cannot be zero.
    return max(
        quadratic_scale,
        linear_scale,
        np.finfo(float).tiny,
    )


def quadratic_projected_gradient_residual(
    C: np.ndarray,
    s: np.ndarray,
    z: np.ndarray,
) -> float:
    """Compute the scale-normalized projected-gradient residual.

    For the objective

        f(z) = z.T @ C @ z - s.T @ z

    scale C and s by the same positive factor, then compute:

        a = max(||C||_2, ||s||_inf, np.finfo(float).tiny)
        C_scaled = C / a
        s_scaled = s / a
        H = C_scaled + C_scaled.T
        g = H @ z - s_scaled
        L = max(lambda_max(H), 1)
        p = projection_Delta(z - g / L)
        G_L(z) = L * (z - p)
        residual = ||G_L(z)||_inf

    Here Delta is the probability simplex, H is the scaled Hessian,
    and lambda_max(H) is its largest eigenvalue. For a feasible point,
    a smaller residual better satisfies first-order optimality.

    Args:
        C: Quadratic-term matrix of shape ``(d, d)``.
        s: Linear-term vector of length d.
        z: Feasible simplex point of length d to assess.

    Returns:
        Scale-normalized L-infinity projected-gradient residual.
    """
    # Convert C to a float matrix and s and z to finite 1D arrays.
    C = np.asarray(C, dtype=float)
    s = _as_1d_float(s, "s")
    z = _as_1d_float(z, "z")

    # a = max(||C||_2, ||s||_inf, np.finfo(float).tiny).
    objective_scale = quadratic_problem_scale(C=C, s=s,)

    # Scale C and s equally to preserve the objective's optimum.
    C_scaled = C / objective_scale
    s_scaled = s / objective_scale

    # H = C_scaled + C_scaled.T is the scaled Hessian.
    hessian = C_scaled + C_scaled.T

    # L = max(lambda_max(H), 1) sets the gradient-step denominator.
    # The floor avoids tiny denominators for weak quadratic terms.
    lipschitz_constant = max(
        float(np.linalg.eigvalsh(hessian)[-1]),
        1.0,
    )

    # g = H @ z - s_scaled is the scaled objective gradient at z.
    gradient = hessian @ z - s_scaled

    # p = projection_Delta(z - g / L).
    projected = project_to_probability_simplex(
        z - gradient / lipschitz_constant
    )

    # G_L(z) = L * (z - p) vanishes at a first-order optimum.
    gradient_mapping = lipschitz_constant * (z - projected)

    # The infinity norm is the largest absolute mapping component.
    return float(np.linalg.norm(gradient_mapping, ord=np.inf,))


def _prepare_problem8_quadratic_inputs(
    C: np.ndarray,
    s: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Validate quadratic inputs and return symmetrized coefficients.

    Args:
        C: Quadratic-term matrix.
        s: Linear-term vector.

    Returns:
        ``(C, s, d)``, where d is the number of features.

    Raises:
        ValueError: If C or s violates solver requirements.
    """
    C = np.asarray(C, dtype=float)

    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("C must be square.")

    d = C.shape[0]

    if not np.all(np.isfinite(C)):
        raise ValueError("C contains NaN or Inf.")

    # Only the symmetric part of C affects the objective.
    C = 0.5 * (C + C.T)

    c_eigenvalues = np.linalg.eigvalsh(C)
    minimum_eigenvalue = float(c_eigenvalues[0])

    if minimum_eigenvalue < -1e-10:
        raise ValueError(
            "C is not positive semidefinite for the convex AGRM "
            f"subproblem; minimum eigenvalue: {minimum_eigenvalue:.6e}."
        )

    s = _as_1d_float(s, "s")

    if s.size != d:
        raise ValueError("Length of s must match the dimension of C.")

    return C, s, d


def _prepare_problem8_initial_value(
    z0: Optional[np.ndarray],
    d: int,
) -> np.ndarray:
    """Construct a feasible initial point on the probability simplex.

    Args:
        z0: Optional raw initial point.
        d: Number of decision variables.

    Returns:
        Feasible initial point of length d.

    Raises:
        ValueError: If z0 has the wrong length or invalid values.
    """
    if z0 is None:
        return np.ones(d, dtype=float) / d

    z_initial_raw = _as_1d_float(z0, "z0")

    if z_initial_raw.size != d:
        raise ValueError("Length of z0 must match the dimension of C.")

    return project_to_probability_simplex(z_initial_raw)


def _validate_problem8_solver_settings(
    max_iter: int,
    ftol: float,
    kkt_tol: float,
    constraint_tol: float,
) -> None:
    """Validate SLSQP settings and acceptance tolerances.

    Args:
        max_iter: Maximum iteration count.
        ftol: SLSQP stopping tolerance.
        kkt_tol: Projected-gradient residual threshold.
        constraint_tol: Simplex-constraint violation threshold.

    Raises:
        ValueError: If the iteration count or tolerances are invalid.
    """
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    if ftol <= 0.0 or kkt_tol <= 0.0 or constraint_tol <= 0.0:
        raise ValueError("ftol, kkt_tol, and constraint_tol must be positive.")


def _problem8_objective(
    z_value: np.ndarray,
    C: np.ndarray,
    s: np.ndarray,
) -> float:
    """Compute the AGRM Eq. (8) objective at the specified scale."""
    return float(z_value.T @ C @ z_value - s.T @ z_value)


def _problem8_gradient(
    z_value: np.ndarray,
    C: np.ndarray,
    s: np.ndarray,
) -> np.ndarray:
    """Compute the objective's analytical gradient at this scale."""
    return (C + C.T) @ z_value - s


def _record_problem8_objective(
    z_value: np.ndarray,
    *,
    C: np.ndarray,
    s: np.ndarray,
    objective_history: List[float],
) -> None:
    """Record the original-scale objective in the SLSQP callback."""
    objective_history.append(_problem8_objective(z_value, C, s))


def _problem8_simplex_sum_constraint(z_value: np.ndarray) -> float:
    """Compute the probability-simplex equality residual."""
    return float(np.sum(z_value) - 1.0)


def _problem8_simplex_sum_jacobian(z_value: np.ndarray) -> np.ndarray:
    """Return the simplex equality constraint's analytical Jacobian."""
    return np.ones_like(z_value)


def _run_problem8_optimizer(
    C: np.ndarray,
    s: np.ndarray,
    C_solver: np.ndarray,
    s_solver: np.ndarray,
    z_initial: np.ndarray,
    max_iter: int,
    ftol: float,
) -> Tuple[Any, List[float]]:
    """Run SLSQP and record original-scale objectives per callback.

    Args:
        C: Quadratic-term matrix at the original scale.
        s: Linear-term vector at the original scale.
        C_solver: Scaled quadratic matrix passed to the solver.
        s_solver: Scaled linear vector passed to the solver.
        z_initial: Feasible simplex starting point.
        max_iter: Maximum SLSQP iterations.
        ftol: SLSQP stopping tolerance.

    Returns:
        ``(result, objective_history)``.
    """
    # Start history with the initial objective at its original scale.
    objective_history = [_problem8_objective(z_initial, C, s)]

    # Nonnegative bounds and a unit sum define the simplex.
    bounds = [(0.0, None)] * z_initial.size
    equality_constraint = {
        "type": "eq",
        "fun": _problem8_simplex_sum_constraint,
        "jac": _problem8_simplex_sum_jacobian,
    }

    # Bind scaled coefficients only for the solver objective and gradient.
    result = minimize(                          # Call the SciPy optimizer.
        fun=_problem8_objective,                # Objective function
        x0=z_initial,                           # Feasible initial point
        args=(C_solver, s_solver),              # Scaled coefficients
        jac=_problem8_gradient,                 # Analytical gradient
        method="SLSQP",                         # Solver method
        bounds=bounds,                          # Nonnegative components
        constraints=[equality_constraint],      # Components sum to one
        callback=partial(                       # Record each iteration
            _record_problem8_objective,
            C=C,                                # Unscaled quadratic term
            s=s,                                # Unscaled linear term
            objective_history=objective_history,
        ),
        options={
            "maxiter": int(max_iter),            # Maximum iterations
            "ftol": float(ftol),                 # Stopping tolerance
            "disp": False,                      # Suppress solver output
        },
    )

    return result, objective_history


def _assess_problem8_result(
    result: Any,
    C: np.ndarray,
    s: np.ndarray,
    C_solver: np.ndarray,
    s_solver: np.ndarray,
    objective_history: List[float],
    constraint_tol: float,
    kkt_tol: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Assess raw and projected solutions and summarize convergence.

    Args:
        result: SciPy SLSQP result.
        C: Original-scale quadratic matrix.
        s: Original-scale linear vector.
        C_solver: Scaled quadratic matrix supplied to the solver.
        s_solver: Scaled linear vector supplied to the solver.
        objective_history: Original-scale history; final value may be added.
        constraint_tol: Simplex-constraint violation threshold.
        kkt_tol: Projected-gradient residual threshold.

    Returns:
        ``(z, diagnostics)``, where z is the projected solution.

    Raises:
        RuntimeError: If the solver output has the wrong size or is not
            finite.
    """
    z_raw = np.asarray(result.x, dtype=float).reshape(-1)

    if z_raw.size != C.shape[0] or not np.all(np.isfinite(z_raw)):
        raise RuntimeError("SLSQP returned a wrong-sized or nonfinite solution.")

    # Check the raw output so projection cannot hide major violations.
    raw_feasibility_residual = _simplex_feasibility_residual(z_raw)

    # Remove roundoff-level violations and check final feasibility.
    z = project_to_probability_simplex(z_raw)
    projection_adjustment = float(np.linalg.norm(z - z_raw))
    feasibility_residual = _simplex_feasibility_residual(z)

    # Use the helper's consistent scale-normalized L-infinity residual.
    projected_gradient_residual = quadratic_projected_gradient_residual(
        C=C,
        s=s,
        z=z,
    )

    # Record final objectives at original and solver scales.
    final_objective = _problem8_objective(z, C, s)
    final_solver_objective = _problem8_objective(z, C_solver, s_solver)

    if not np.isclose(
        objective_history[-1],
        final_objective,
        rtol=0.0,
        atol=np.finfo(float).eps,
    ):
        objective_history.append(final_objective)

    # All four checks must pass for convergence.
    converged = bool(
        result.success
        and raw_feasibility_residual <= constraint_tol
        and feasibility_residual <= constraint_tol
        and projected_gradient_residual <= kkt_tol
    )

    # Preserve the original failure names and their order.
    failed_checks = []

    if not result.success:
        failed_checks.append("solver_status")

    if raw_feasibility_residual > constraint_tol:
        failed_checks.append("raw_feasibility")

    if feasibility_residual > constraint_tol:
        failed_checks.append("final_feasibility")

    if projected_gradient_residual > kkt_tol:
        failed_checks.append("scale_normalized_linf_projected_gradient_kkt")

    diagnostics = {
        "converged": converged,
        "failed_checks": failed_checks,
        "final_objective": final_objective,
        "final_solver_objective": final_solver_objective,
        "raw_feasibility_residual": raw_feasibility_residual,
        "final_feasibility_residual": feasibility_residual,
        "projection_adjustment_norm": projection_adjustment,
        "final_projected_gradient_residual": projected_gradient_residual,
    }
    return z, diagnostics


def _build_problem8_info(
    result: Any,
    objective_scale: float,
    objective_history: List[float],
    diagnostics: Dict[str, Any],
    max_iter: int,
    ftol: float,
    kkt_tol: float,
    constraint_tol: float,
) -> Dict[str, Any]:
    """Assemble the SLSQP report for the Eq. (8) subproblem.

    Combine solver status, original-scale objective history, acceptance
    metrics, and configured thresholds. This only organizes computed
    values; it does not repeat convergence checks.

    Args:
        result: SciPy SLSQP result with iterations, evaluations, success,
            status code, and message.
        objective_scale: Positive factor used to scale C and s.
        objective_history: Original-scale objective history; stored
            directly in the report without copying.
        diagnostics: Acceptance results, objectives, feasibility,
            projection adjustment, and projected-gradient residual.
        max_iter: Configured maximum SLSQP iterations.
        ftol: Configured SLSQP stopping tolerance.
        kkt_tol: Acceptance threshold for projected-gradient residual.
        constraint_tol: Acceptance threshold for simplex feasibility.

    Returns:
        Report with solver metadata and status, acceptance checks,
        objective history and final values at both scales, feasibility
        and gradient residuals, projection adjustment, and settings.
    """
    return {
        "solver": "scipy.optimize.minimize",
        "method": "SLSQP",
        "objective_scale": float(objective_scale),
        "objective_was_scaled_for_solver": True,
        "kkt_residual_norm": "L_inf",
        "kkt_residual_is_scale_normalized": True,
        "n_iter": int(result.nit),
        "n_function_evaluations": int(result.nfev),
        "n_gradient_evaluations": int(result.njev),
        "solver_success": bool(result.success),
        "solver_status": int(result.status),
        "solver_message": str(result.message),
        "converged": diagnostics["converged"],
        "failed_checks": diagnostics["failed_checks"],
        "objective_history": objective_history,
        "final_objective": diagnostics["final_objective"],
        "final_solver_objective": diagnostics["final_solver_objective"],
        "raw_feasibility_residual": diagnostics["raw_feasibility_residual"],
        "final_feasibility_residual": diagnostics["final_feasibility_residual"],
        "projection_adjustment_norm": diagnostics["projection_adjustment_norm"],
        "final_projected_gradient_residual": (
            diagnostics["final_projected_gradient_residual"]
        ),
        "settings": {
            "max_iter": int(max_iter),
            "ftol": float(ftol),
            "kkt_tol": float(kkt_tol),
            "constraint_tol": float(constraint_tol),
        },
    }


def solve_problem8_slsqp(
    C: np.ndarray,
    s: np.ndarray,
    z0: Optional[np.ndarray] = None,
    max_iter: int = 5000,
    ftol: float = 1e-12,
    kkt_tol: float = 1e-6,
    constraint_tol: float = 1e-9,
    raise_on_nonconvergence: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """Solve the convex AGRM Eq. (8) quadratic program with SciPy SLSQP.
    
    For fixed lambda, set C = lambda * A and let s be raw feature scores:
        min_z:  f(z) = z.T @ C @ z - s.T @ z
        s.t.   sum(z) = 1, z >= 0
    
    Write Delta = {z | sum(z) = 1, z >= 0}. The steps are:
    
    1. Validate inputs and symmetrize the quadratic matrix:
           C <- (C + C.T) / 2
    
       Check finite values, dimensions matching s, and the minimum
       eigenvalue against the numerical tolerance.
    
    2. Scale both terms by the same positive factor:
           a = max(||C||_2, ||s||_inf, np.finfo(float).tiny)
           C_solver = C / a
           s_solver = s / a
    
       Since f_solver(z) = f(z) / a, scaling preserves the optimum.
    
    3. Use a uniform start if z0 is absent; otherwise project z0:
    
           z_initial = (1/d) * 1                 if z0 is None
           z_initial = projection_Delta(z0)      otherwise
    
    4. Solve with SLSQP, an analytical gradient, and simplex constraints:
           min_{z in Delta}: z.T @ C_solver @ z - s_solver.T @ z
           gradient(z) = (C_solver + C_solver.T) @ z - s_solver
    
       Record the unscaled f(z) in iteration history.
    
    5. Check constraint violation in raw solver output before projection:
           r_raw = max(|sum(z_raw) - 1|, max(0, -min(z_raw)))
           
           z = projection_Delta(z_raw)
    
           r_final = max(|sum(z) - 1|, max(0, -min(z)))
    
       Checking r_raw prevents projection from hiding solver violations.
    
    6. Compute the scale-normalized projected-gradient residual at z:
           g = (C_solver + C_solver.T) @ z - s_solver
           
           L = max(lambda_max(C_solver + C_solver.T), 1)
           r_kkt = ||L * (z - projection_Delta(z - g/L))||_inf
    
       lambda_max is the largest eigenvalue. Smaller r_kkt means better
       first-order optimality.
    
    7. Set converged=True only if all conditions hold:
    
           result.success
           r_raw <= constraint_tol
           r_final <= constraint_tol
           r_kkt <= kkt_tol
    
       Also record both final objective values and acceptance checks.
    
    Args:
        C: Quadratic matrix, symmetrized and checked for approximate
            positive semidefiniteness.
        s: Linear vector with dimension matching C.
        z0: Optional start, projected onto the simplex if supplied.
        max_iter: Maximum SLSQP iterations.
        ftol: Internal SLSQP stopping tolerance.
        kkt_tol: Acceptance threshold for r_kkt.
        constraint_tol: Acceptance threshold for r_raw and r_final.
        raise_on_nonconvergence: Whether to raise on failed acceptance.
            If False, inspect ``info["converged"]`` in the returned result.
    
    Returns:
        ``(z, info)`` with the projected solution, solver status,
        original-scale history, final objectives, and residuals.
    
    Raises:
        ValueError: If input matrices, vectors, or settings are invalid.
        RuntimeError: If SLSQP returns an invalid solution or acceptance
            fails when raising is requested.
    """
    # Validate C and s, symmetrize C, and get decision-variable count d.
    C, s, d = _prepare_problem8_quadratic_inputs(C, s)

    # Calculate a shared scale factor for both objective terms.
    objective_scale = quadratic_problem_scale(C=C, s=s)

    # Scale C and s equally to preserve the optimum.
    C_solver = C / objective_scale
    s_solver = s / objective_scale

    # Convert the optional start to a feasible simplex point.
    z_initial = _prepare_problem8_initial_value(z0, d)

    # Validate iteration count and stopping and acceptance tolerances.
    _validate_problem8_solver_settings(
        max_iter,
        ftol,
        kkt_tol,
        constraint_tol,
    )

    # Run SLSQP on scaled inputs; retain original-scale objective history.
    result, objective_history = _run_problem8_optimizer(
        C=C,
        s=s,
        C_solver=C_solver,
        s_solver=s_solver,
        z_initial=z_initial,
        max_iter=max_iter,
        ftol=ftol,
    )

    # Check raw output, project it, and calculate final and KKT residuals.
    z, diagnostics = _assess_problem8_result(
        result=result,
        C=C,
        s=s,
        C_solver=C_solver,
        s_solver=s_solver,
        objective_history=objective_history,
        constraint_tol=constraint_tol,
        kkt_tol=kkt_tol,
    )

    # Collect solver status, objectives, residuals, and settings.
    info = _build_problem8_info(
        result=result,
        objective_scale=objective_scale,
        objective_history=objective_history,
        diagnostics=diagnostics,
        max_iter=max_iter,
        ftol=ftol,
        kkt_tol=kkt_tol,
        constraint_tol=constraint_tol,
    )

    # Raise on failed acceptance only when the caller requests it.
    if not info["converged"] and raise_on_nonconvergence:
        raise RuntimeError(
            "The AGRM Eq. (8) SLSQP solution failed convergence checks. "
            f"status={info['solver_status']}, "
            f"message={info['solver_message']}, "
            f"iterations={info['n_iter']}, "
            f"objective scale={objective_scale:.6e}, "
            "raw feasibility residual="
            f"{info['raw_feasibility_residual']:.6e}, "
            "scale-normalized L-infinity projected-gradient/KKT residual="
            f"{info['final_projected_gradient_residual']:.6e}."
        )

    # Return the projected solution and full diagnostics.
    return z, info


@dataclass
class AGRMResult:
    """Result returned by AGRM."""
    z: np.ndarray                 # Refined feature score z from the paper
    lambda_: float                # Automatic weight lambda from the paper
    selected_idx: Optional[np.ndarray] = None  # Top feature indices
    info: Optional[Dict] = None    # Convergence details

def agrm(
    A: np.ndarray,
    s: np.ndarray,
    top_t: Optional[int] = None,
    z0: Optional[np.ndarray] = None,
    outer_max_iter: int = 200,
    outer_tol: float = 1e-8,
    slsqp_max_iter: int = 2000,
    slsqp_ftol: float = 1e-12,
    kkt_tol: float = 1e-6,
    constraint_tol: float = 1e-9,
    eps: float = 1e-12,
    raise_on_nonconvergence: bool = True,
) -> AGRMResult:
    """Solve AGRM by alternating updates of lambda and z.

    The paper's Eq. (1) objective is:

        F(z, lambda) = lambda**2 * (z.T @ A @ z) - lambda * (z.T @ s)

    Subject to ``sum(z) = 1`` and ``z >= 0``, A is electrode redundancy,
    s contains raw feature scores, and z contains refined weights.

    Each outer iteration proceeds as follows:

    1. Fix z and compute lambda from the paper's Eq. (7):

           lambda_used = (z.T @ s) / (2 * z.T @ A @ z)

    2. Fix lambda_used, set C = lambda_used * A, and solve Eq. (8)
       with SLSQP:

           min_z: z.T @ C @ z - z.T @ s
           s.t.  sum(z) = 1, z >= 0

    3. Recompute lambda_after from updated z for the next iteration,
       and evaluate the Eq. (1) objective.

    4. Check subproblem status, changes in z, lambda, and objective,
       plus the projected-gradient residual at updated values. Stop
       only when all thresholds are met.

    This retains Algorithm 4's outer alternation but solves fixed-lambda
    Eq. (8) with SciPy SLSQP rather than the paper's ALM method.

    Args:
        A: Electrode redundancy matrix of shape ``(d, d)``; symmetrized
            and checked for positive semidefiniteness within tolerance.
        s: Raw scores of length d; larger means more important. Values
            below ``-eps`` are rejected and small negatives are zeroed.
        top_t: Optional number of top features to select by final z.
        z0: Optional starting weights; uniform if absent, otherwise
            projected onto the probability simplex.
        outer_max_iter: Maximum outer alternations.
        outer_tol: Threshold for changes in z, lambda, and objective.
        slsqp_max_iter: Maximum SLSQP iterations per Eq. (8) subproblem.
        slsqp_ftol: Internal SLSQP stopping tolerance.
        kkt_tol: Projected-gradient residual threshold.
        constraint_tol: Simplex-feasibility threshold for Eq. (8).
        eps: Numerical tolerance for negative scores and small divisors.
        raise_on_nonconvergence: Whether to raise on failed acceptance.
            If False, inspect ``info["converged"]`` in the result.

    Returns:
        AGRMResult with final weights z and lambda_, optional top_t
        indices, iteration history, subproblem reports, and convergence.

    Raises:
        ValueError: If A, s, z0, top_t, or solver settings are invalid.
        RuntimeError: If lambda cannot be updated or required convergence
            checks fail.
    """
    # Convert A to floats and s to a finite 1D array.
    A = np.asarray(A, dtype=float)
    s = _as_1d_float(s, "s")

    # A must be square; its size d is the electrode or feature count.
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square.")
    d = A.shape[0]

    # Each feature must have one raw score.
    if s.size != d:
        raise ValueError("Length of s must match the dimension of A.")

    # Eigenvalue analysis and quadratic programming require finite A.
    if not np.all(np.isfinite(A)):
        raise ValueError("A contains NaN or Inf.")

    # Reject clearly negative raw scores.
    if np.any(s < -eps):
        raise ValueError(
            "AGRM requires nonnegative feature scores s; align their "
            "direction first."
        )

    # Clip small negative values within tolerance to zero.
    s = np.maximum(s, 0.0)

    # Nearly zero scores cannot provide a meaningful ranking.
    if float(np.sum(s)) <= eps:
        raise ValueError("All feature scores are zero; AGRM ranking is undefined.")

    # Both outer and inner solvers need at least one iteration.
    if outer_max_iter < 1 or slsqp_max_iter < 1:
        raise ValueError("outer_max_iter and slsqp_max_iter must be at least 1.")

    # Convergence and numerical safeguard tolerances must be positive.
    if (
        outer_tol <= 0.0
        or slsqp_ftol <= 0.0
        or kkt_tol <= 0.0
        or constraint_tol <= 0.0
        or eps <= 0.0
    ):
        raise ValueError(
            "outer_tol, slsqp_ftol, kkt_tol, constraint_tol, and eps "
            "must be positive."
        )

    # Symmetrize A to remove minor floating-point asymmetry.
    A = 0.5 * (A + A.T)

    # A clearly negative eigenvalue makes the fixed-lambda problem
    # nonconvex.
    minimum_eigenvalue = float(np.linalg.eigvalsh(A)[0])
    if minimum_eigenvalue < -1e-10:
        raise ValueError(
            "A must be positive semidefinite; "
            f"minimum eigenvalue: {minimum_eigenvalue:.6e}."
        )

    # Give each feature weight 1/d when no start is provided.
    if z0 is None:
        z = np.ones(d) / d
    else:
        # Validate the supplied start, then project it onto the simplex.
        z0_array = _as_1d_float(z0, "z0")
        if z0_array.size != d:
            raise ValueError("Length of z0 must match the dimension of A.")
        z = project_to_probability_simplex(z0_array)

    # Track updated lambda and the value used for each subproblem.
    lambda_history = []
    lambda_used_history = []

    # Keep each Eq. (8) subproblem's complete solver report.
    subproblem_info_list = []

    # Keep outer changes and projected-gradient residuals.
    outer_z_change_history = []
    outer_lambda_change_history = []
    outer_objective_history = []
    outer_objective_change_history = []
    outer_projected_gradient_history = []

    # The first iteration has no previous objective to compare.
    previous_objective = None

    # Mark convergence only after all checks pass.
    converged = False
    stop_reason = "maximum_iterations"

    # Update lambda first, then solve for z with lambda fixed.
    for outer_it in range(outer_max_iter):
        # Keep the previous z to measure weight change.
        z_old = z.copy()

        # Reuse A @ z in the Eq. (7) denominator.
        Az = A @ z
        denominator = 2.0 * float(z.T @ Az)

        # A tiny denominator makes the lambda update unstable or undefined.
        if denominator <= eps:
            raise RuntimeError("z^T A z is too small to update lambda by Eq. (7).")

        # Eq. (7): lambda = (z.T @ s) / (2 * z.T @ A @ z).
        lambda_used = float(z.T @ s) / denominator

        # Reject a negative lambda beyond tolerance.
        if lambda_used < -eps:
            raise RuntimeError("Eq. (7) produced a negative lambda.")

        # Clip a tiny negative value and record the lambda used.
        lambda_used = max(lambda_used, 0.0)
        lambda_used_history.append(lambda_used)

        # Fix lambda_used and set C = lambda_used * A.
        # The subproblem objective is Eq. (8): z.T @ C @ z - z.T @ s.
        C = lambda_used * A

        # Solve Eq. (8) starting from the previous z.
        z, subproblem_info = solve_problem8_slsqp(
            C=C,
            s=s,
            z0=z,
            max_iter=slsqp_max_iter,
            ftol=slsqp_ftol,
            kkt_tol=kkt_tol,
            constraint_tol=constraint_tol,
            raise_on_nonconvergence=raise_on_nonconvergence,
        )

        # Save this SLSQP status, objective, and residual report.
        subproblem_info_list.append(subproblem_info)

        # Recompute the Eq. (7) denominator using the new z.
        final_denominator = 2.0 * float(z.T @ A @ z)
        if final_denominator <= eps:
            raise RuntimeError(
                "Updated z^T A z is too small to compute final lambda."
            )

        # lambda_after matches updated z and tests the fixed point.
        lambda_after = float(z.T @ s) / final_denominator
        lambda_after = max(lambda_after, 0.0)
        lambda_history.append(lambda_after)

        # Measure scale-protected change in z; its denominator is one
        # because simplex points have norm at most one.
        relative_z_change = float(
            np.linalg.norm(z - z_old) / max(1.0, np.linalg.norm(z_old))
        )

        # Measure scale-protected change in lambda.
        relative_lambda_change = float(
            abs(lambda_after - lambda_used) / max(1.0, abs(lambda_used))
        )

        # Evaluate the original Eq. (1) objective at (z, lambda_after).
        objective = float(
            lambda_after**2 * (z.T @ A @ z) - lambda_after * (z.T @ s)
        )

        # The first iteration cannot pass the objective-change check.
        if previous_objective is None:
            relative_objective_change = np.inf
        else:
            # Compare with the prior objective using a denominator >= 1.
            relative_objective_change = float(
                abs(objective - previous_objective)
                / max(1.0, abs(previous_objective))
            )

        # Recheck the projected-gradient residual at updated values.
        final_projected_gradient = quadratic_projected_gradient_residual(
            C=lambda_after * A,
            s=s,
            z=z,
        )

        # Record five outer-iteration diagnostics.
        outer_z_change_history.append(relative_z_change)
        outer_lambda_change_history.append(relative_lambda_change)
        outer_objective_history.append(objective)
        outer_objective_change_history.append(relative_objective_change)
        outer_projected_gradient_history.append(final_projected_gradient)

        # Stop when the subproblem and all outer checks pass.
        if (
            subproblem_info["converged"]
            and relative_z_change <= outer_tol
            and relative_lambda_change <= outer_tol
            and relative_objective_change <= outer_tol
            and final_projected_gradient <= kkt_tol
        ):
            converged = True
            stop_reason = "outer_fixed_point_and_kkt_tolerances"
            break

        # Save the objective for comparison in the next iteration.
        previous_objective = objective

    # Raise if convergence failed by the iteration limit and requested.
    if not converged and raise_on_nonconvergence:
        raise RuntimeError(
            "AGRM outer alternation did not converge. "
            f"iterations={outer_it + 1}, "
            f"relative z change={outer_z_change_history[-1]:.6e}, "
            "relative lambda change="
            f"{outer_lambda_change_history[-1]:.6e}, "
            "relative objective change="
            f"{outer_objective_change_history[-1]:.6e}, "
            "projected-gradient residual="
            f"{outer_projected_gradient_history[-1]:.6e}."
        )

    # Do not select a final subset unless top_t is specified.
    selected_idx = None
    if top_t is not None:
        # Convert the requested count to an integer and check its range.
        top_t = int(top_t)
        if top_t <= 0 or top_t > d:
            raise ValueError("top_t must be in [1, d].")

        # Select top_t feature indices by descending final z.
        selected_idx = np.argsort(-z)[:top_t]

    # Collect algorithm ID, settings, history, and final acceptance metrics.
    info = {
        "algorithm": "AGRM",
        "subproblem_solver": "SciPy SLSQP",
        "solver_version": "scipy_slsqp_kkt_v2",
        "solver_settings": {
            "outer_max_iter": int(outer_max_iter),
            "outer_tol": float(outer_tol),
            "slsqp_max_iter": int(slsqp_max_iter),
            "slsqp_ftol": float(slsqp_ftol),
            "kkt_tol": float(kkt_tol),
            "constraint_tol": float(constraint_tol),
        },
        "outer_iter": outer_it + 1,
        "converged": converged,
        "stop_reason": stop_reason,
        "lambda_history": lambda_history,
        "lambda_used_history": lambda_used_history,
        "subproblem_info_list": subproblem_info_list,
        "outer_z_change_history": outer_z_change_history,
        "outer_lambda_change_history": outer_lambda_change_history,
        "outer_objective_history": outer_objective_history,
        "outer_objective_change_history": (
            outer_objective_change_history
        ),
        "outer_projected_gradient_history": (
            outer_projected_gradient_history
        ),
        "final_outer_z_change": outer_z_change_history[-1],
        "final_outer_lambda_change": outer_lambda_change_history[-1],
        "final_outer_objective_change": (
            outer_objective_change_history[-1]
        ),
        "final_outer_projected_gradient_residual": (
            outer_projected_gradient_history[-1]
        ),
    }

    # Return final z, updated lambda, optional indices, and diagnostics.
    return AGRMResult(
        z=z,
        lambda_=lambda_history[-1],
        selected_idx=selected_idx,
        info=info,
    )

#%% AGRM-based single-subject electrode ranking

def feature_selection_agrm_wrapper(
    A: np.ndarray,
    s: np.ndarray,
    top_t: Optional[int] = None,
    *,
    score_direction: str = "higher",
    normalize_s: bool = True,
    store_A: bool = True,
    **kwargs,
) -> AGRMResult:
    """Prepare feature scores and run AGRM with a supplied matrix.

    Build A before calling this function. Its rows and columns must
    correspond to elements of s at the same electrode or feature level.

    Processing steps:

    1. Validate finite square A and symmetrize it:
           A <- (A + A.T) / 2

    2. For ``"lower"`` scores, convert smaller-is-better to
       larger-is-better with ``s_prepared <- max(s) - s``. For
       ``"higher"``, retain the original direction.

    3. If normalize_s is True, apply L1 normalization without shifting
       the minimum: ``s_prepared <- s_prepared / sum(s_prepared)``.

    4. Validate score count and optional top_t, call agrm(), and record
       preprocessing settings in the result's info.

    Args:
        A: Supplied redundancy matrix of shape ``(n_features,
            n_features)``.
        s: Raw scores corresponding to A, length n_features.
        top_t: Optional selection count. None returns full z without
            ``selected_idx``.
        score_direction: ``"higher"`` means larger is better;
            ``"lower"`` means smaller is better.
        normalize_s: Whether to L1-normalize after direction adjustment.
            This does not guarantee negative raw scores become nonnegative.
        store_A: Whether to store symmetrized A in ``result.info["A"]``.
        **kwargs: Additional agrm() options such as iteration limits
            and convergence tolerances.

    Returns:
        AGRMResult with final z, lambda_, optional selected_idx, and
        info recording A's source and score preprocessing settings.

    Raises:
        ValueError: If A is invalid, s has the wrong length, top_t is
            out of range, or score or AGRM validation fails.
        RuntimeError: If AGRM fails and its options request an exception.
    """
    # Convert the supplied redundancy matrix to floats.
    A = np.asarray(A, dtype=float)

    # Each score corresponds to one row and column, so A must be square.
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be 2D and square: (n_features, n_features).")

    # Reject NaN or infinity in the redundancy matrix.
    if not np.all(np.isfinite(A)):
        raise ValueError("A contains NaN or Inf.")

    # Symmetrize A to reduce numerical asymmetry.
    A = 0.5 * (A + A.T)

    # Matrix size is the number of electrodes or features.
    d = A.shape[0]

    # Align score direction and optionally apply L1 normalization.
    s_prepared = prepare_feature_score(
        s,
        score_direction=score_direction,
        normalize=normalize_s,
    )

    # Each electrode or feature needs exactly one score.
    if s_prepared.size != d:
        raise ValueError(
            f"Length of s must match A: len(s)={s_prepared.size}, "
            f"A.shape={A.shape}."
        )

    # Convert and validate top_t when supplied.
    if top_t is not None:
        top_t = int(top_t)
        if top_t <= 0 or top_t > d:
            raise ValueError(f"top_t must be in [1, {d}] or None.")

    # Solve AGRM using symmetrized A and prepared scores.
    result = agrm(A=A, s=s_prepared, top_t=top_t, **kwargs)

    # Ensure the result has a dictionary for preprocessing details.
    if result.info is None:
        result.info = {}

    # Record matrix source, actual AGRM scores, and preprocessing options.
    result.info["A_source"] = "provided"
    result.info["s_prepared"] = s_prepared
    result.info["score_direction"] = score_direction
    result.info["normalize_s"] = normalize_s

    # Optionally store symmetrized A; skip large matrices with store_A=False.
    if store_A:
        result.info["A"] = A

    # Return the AGRMResult with added details.
    return result


def rank_array(x, ascending=False, start=1):
    """Assign unique integer ranks to a 1D array in the given order.

    Sort the original indices and assign ranks from start onward.
    Equal values receive distinct ranks rather than averaged ties.

    Args:
        x: One-dimensional array to rank.
        ascending: True ranks small to large; False ranks large to small.
        start: Starting integer rank; defaults to 1.

    Returns:
        Integer ranks aligned with x; smaller ranks are better.

    Raises:
        ValueError: If x is not one-dimensional.
    """
    # Convert to NumPy while preserving the input value type.
    x = np.asarray(x)

    # Only one-dimensional scores are accepted.
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional array.")

    # Get sorted original indices; negate values for descending order.
    order = np.argsort(x) if ascending else np.argsort(-x)

    # Assign distinct integer ranks in sorted order.
    ranks = np.empty(len(x), dtype=int)
    ranks[order] = np.arange(start, start + len(x))

    # Return ranks in the original positions of x.
    return ranks


def rank_array_with_ties(x, ascending=False, start=1, eps=1e-12):
    """Assign ranks to 1D scores, allowing ties.

    Sort in the chosen direction and group consecutive values close to
    the group's first score. Each member receives the mean rank of the
    positions occupied by its group:

        average_rank = (first_rank + last_rank) / 2

    Approximate equality uses ``np.isclose(..., atol=eps)`` with NumPy's
    default relative tolerance.

    Args:
        x: One-dimensional scores to rank.
        ascending: True favors smaller scores; False favors larger ones.
        start: Starting rank; defaults to 1.
        eps: Threshold for zeroing small values and absolute tolerance
            for ``np.isclose``.

    Returns:
        Float ranks aligned with x; ties share the same average rank.

    Raises:
        ValueError: If x is not one-dimensional or is empty.
    """
    # Convert to float scores without modifying the original input.
    x = np.asarray(x, dtype=float)

    # Ranking requires a one-dimensional array.
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional array.")

    # An empty array has no ranks to assign.
    n = x.size
    if n == 0:
        raise ValueError("x cannot be empty.")

    # Copy scores and zero values whose magnitude is below eps.
    x_clean = x.copy()
    x_clean[np.abs(x_clean) < eps] = 0.0

    # Sort original positions by increasing or decreasing score.
    if ascending:
        order = np.argsort(x_clean)
    else:
        order = np.argsort(-x_clean)

    # Arrange scores in rank order and allocate ranks.
    sorted_x = x_clean[order]
    ranks_sorted = np.zeros(n, dtype=float)

    # i points to the first item of the next tie group.
    i = 0
    while i < n:
        # Start j after the group's first item to find its end.
        j = i + 1

        # Include consecutive scores close to the first in this group.
        while j < n and np.isclose(sorted_x[j], sorted_x[i], atol=eps):
            j += 1

        # This group occupies ranks start+i through start+j-1.
        first_rank = start + i
        last_rank = start + j - 1

        # Give every member the mean of those occupied ranks.
        avg_rank = (first_rank + last_rank) / 2.0
        ranks_sorted[i:j] = avg_rank

        # Continue at the first item of the next group.
        i = j

    # Restore ranks to the original input order.
    ranks = np.empty(n, dtype=float)
    ranks[order] = ranks_sorted

    return ranks


def rank_by_primary_then_secondary(
    primary,
    secondary,
    *,
    primary_ascending=False,
    secondary_ascending=False,
    start=1,
    eps=1e-12,
):
    """Assign unique ranks by primary score, then secondary score.

    By default, sort primary scores descending, then secondary scores
    descending for equal or quantized ties. Every element receives a
    distinct rank even if both keys match.

    Args:
        primary: Primary 1D scores, such as AGRM electrode weights.
        secondary: Equal-length secondary scores, such as raw MI.
        primary_ascending: True favors smaller primary scores;
            defaults to False.
        secondary_ascending: True favors smaller secondary scores;
            defaults to False.
        start: Starting rank; defaults to 1.
        eps: Zeroes scores below this magnitude. When positive, scores
            are also quantized by eps to form sorting keys.

    Returns:
        ``(ranks, order)`` with unique ranks aligned to input and
        original indices in rank order; ``order[0]`` has rank start.

    Raises:
        ValueError: If inputs are not equal-length 1D arrays, are empty,
            or contain NaN or Inf.
    """
    # Convert both score arrays to floats.
    primary = np.asarray(primary, dtype=float)
    secondary = np.asarray(secondary, dtype=float)

    # Both score arrays must be one-dimensional.
    if primary.ndim != 1 or secondary.ndim != 1:
        raise ValueError("primary and secondary must be 1D arrays.")

    # Each element needs both a primary and secondary score.
    if primary.shape != secondary.shape:
        raise ValueError("primary and secondary shapes must match.")

    # Empty input cannot be ranked.
    n = primary.size
    if n == 0:
        raise ValueError("Input cannot be empty.")

    # Sorting keys must be finite.
    if not np.all(np.isfinite(primary)):
        raise ValueError("primary contains NaN or Inf.")

    if not np.all(np.isfinite(secondary)):
        raise ValueError("secondary contains NaN or Inf.")

    # Process small values on copies to retain the original arrays.
    p = primary.copy()
    q = secondary.copy()

    # Set near-zero primary and secondary scores to zero.
    p[np.abs(p) < eps] = 0.0
    q[np.abs(q) < eps] = 0.0

    # Quantize sorting keys by eps when it is positive.
    if eps > 0:
        p_key = np.round(p / eps) * eps
        q_key = np.round(q / eps) * eps
    else:
        # Use cleaned scores directly when quantization is off.
        p_key = p
        q_key = q

    # Negate scores to express larger-is-better in ascending keys.
    primary_key = p_key if primary_ascending else -p_key
    secondary_key = q_key if secondary_ascending else -q_key

    # np.lexsort prioritizes its last key, so put primary last.
    order = np.lexsort((secondary_key, primary_key))

    # Assign unique ranks from start in sorted order.
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(start, start + n, dtype=float)

    return ranks, order


def rank_to_importance_score(ranks, method="minmax"):
    """Map ranks to scores where larger means more important.

    Three mappings are supported:

    - ``"minmax"`` maps the best observed rank to 1, worst to 0,
      and interpolates linearly.
    - ``"inverse"`` maps 1/rank linearly to [0, 1].
    - ``"negative"`` uses -rank without [0, 1] normalization.

    When all ranks are equal or nearly equal, minmax and inverse
    return an array of ones.

    Args:
        ranks: Positive 1D ranks; smaller means more important.
        method: ``"minmax"``, ``"inverse"``, or ``"negative"``.

    Returns:
        Float scores aligned with ranks; larger means more important.
        Minmax and inverse results are usually within [0, 1].

    Raises:
        ValueError: If ranks are not positive, finite, and 1D, or
            method is unsupported.
    """
    # Convert to floats for division and normalization.
    ranks = np.asarray(ranks, dtype=float)

    # Each element is one electrode's rank.
    if ranks.ndim != 1:
        raise ValueError("ranks must be a 1D array.")

    # Reject NaN and infinity before numerical mapping.
    if not np.all(np.isfinite(ranks)):
        raise ValueError("ranks contains NaN or Inf.")

    # Ranks should be positive and usually start at 1.
    if np.any(ranks <= 0):
        raise ValueError("ranks must be positive, usually starting at 1.")

    if method == "minmax":
        # Find the best and worst observed ranks.
        r_min = np.min(ranks)
        r_max = np.max(ranks)

        if np.isclose(r_max, r_min):
            # Assign one when all ranks are equal or nearly equal.
            scores = np.ones_like(ranks)
        else:
            # Score = (worst rank - current rank) / rank range.
            scores = (r_max - ranks) / (r_max - r_min)

    elif method == "inverse":
        # Invert ranks so better ranks have larger values.
        scores = 1.0 / ranks
        s_min = np.min(scores)
        s_max = np.max(scores)

        if np.isclose(s_max, s_min):
            # Assign one when inverse scores are nearly equal.
            scores = np.ones_like(scores)
        else:
            # Map inverse scores linearly to [0, 1].
            scores = (scores - s_min) / (s_max - s_min)

    elif method == "negative":
        # Negate ranks directly; results are not confined to [0, 1].
        scores = -ranks

    else:
        # Reject unsupported mappings.
        raise ValueError('method must be "minmax", "inverse", or "negative".')

    return scores


def compute_subject_electrode_importance(
    X: np.ndarray,
    y: np.ndarray,
    ch_names: Sequence[str],
    *,
    random_state: int,
    n_jobs: int,
    n_neighbors: int = 3,
    redundancy_method: Literal["pearson", "gaussian_rank"] = "gaussian_rank",
    outer_max_iter: int = 200,
    outer_tol: float = 1e-8,
    slsqp_max_iter: int = 2000,
    slsqp_ftol: float = 1e-12,
    kkt_tol: float = 1e-6,
    constraint_tol: float = 1e-9,
) -> tuple[pd.DataFrame, AGRMResult]:
    """Compute one subject's electrode importance and three rankings.

    Each row of X is a trial and each column an electrode. Steps:

    1. Estimate mutual information between electrodes and labels.
    2. Build redundancy matrix A and inspect its eigenvalues, numerical
       rank, and condition number.
    3. Pass A and raw MI scores to AGRM for redundancy-adjusted z.
    4. Compute unique raw MI ranks, tied AGRM average ranks, and unique
       final ranks using AGRM then raw MI as a tiebreaker.
    5. Assemble scores, ranks, and mapped importance scores by electrode.

    Args:
        X: Electrode feature matrix of shape ``(n_trials, n_channels)``.
        y: Trial class labels of length n_trials.
        ch_names: Electrode names in X column order.
        random_state: Random seed for mutual-information estimation.
        n_jobs: Parallel jobs for mutual-information estimation.
        n_neighbors: Neighbor count for continuous-feature MI.
        redundancy_method: ``"pearson"`` uses squared correlations of
            centered features; ``"gaussian_rank"`` first transforms
            columns to normal-rank scores.
        outer_max_iter: Maximum AGRM outer iterations.
        outer_tol: AGRM outer convergence threshold.
        slsqp_max_iter: Maximum SLSQP iterations for each Eq. (8) solve.
        slsqp_ftol: Internal SLSQP stopping tolerance.
        kkt_tol: Projected-gradient residual acceptance threshold.
        constraint_tol: Simplex-violation acceptance threshold.

    Returns:
        ``(result_df, agrm_result)``. Each result_df row has raw MI,
        prepared and AGRM scores, three ranks, and importance scores.
        agrm_result holds the solution and matrix diagnostics.

    Raises:
        ValueError: If dimensions, channel counts, or values are invalid,
            A has a clearly negative eigenvalue, or parameter checks fail.
        RuntimeError: If matrix construction or AGRM solving fails.

    A deficient numerical rank or effective condition number above 1e8
    raises RuntimeWarning while AGRM solving still proceeds.
    """
    # Convert features, flatten labels, and fix electrode-name order.
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).reshape(-1)
    channel_names = list(ch_names)

    # The feature matrix must be trials by electrodes.
    if X.ndim != 2:
        raise ValueError("X must be a 2D matrix.")

    # Each trial needs one matching label.
    if X.shape[0] != y.size:
        raise ValueError("Trial count in X differs from length of y.")

    # Each feature column needs an electrode name.
    if X.shape[1] != len(channel_names):
        raise ValueError("Feature count in X differs from ch_names count.")

    # MI and redundancy calculations require finite features.
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or Inf.")

    # Treat each column as continuous and estimate MI with labels.
    # score_raw follows X column order.
    score_raw = mutual_info_classif(
        X=X,
        y=y,
        discrete_features=False,
        n_neighbors=n_neighbors,
        copy=True,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # Lowercase and strip the method name.
    redundancy_method = str(redundancy_method).strip().lower()

    # Build electrode redundancy without calculating its scalar mean.
    redundancy_matrix = calculate_redundancy_by_method(
        X,
        redundancy_method=redundancy_method,
        output="matrix",
    )

    # Diagnose matrix eigenvalues, numerical rank, and condition number.
    n_redundancy_features = redundancy_matrix.shape[0]

    # Symmetric matrix eigenvalues are returned in ascending order.
    eigenvalues = np.linalg.eigvalsh(
        redundancy_matrix
    )

    # Use extreme eigenvalues for PSD and condition-number checks.
    minimum_eigenvalue = float(eigenvalues[0])
    maximum_eigenvalue = float(eigenvalues[-1])

    # Treat eigenvalues below this threshold as numerical zero.
    # The threshold accounts for size and floating-point precision.
    eigenvalue_tolerance = max(
        1e-12,
        n_redundancy_features
        * np.finfo(float).eps
        * max(1.0, abs(maximum_eigenvalue)),
    )

    # Keep positive eigenvalues above the numerical-zero threshold.
    positive_eigenvalues = eigenvalues[eigenvalues > eigenvalue_tolerance]

    # Numerical rank is the count of effective positive eigenvalues.
    numerical_rank = int(positive_eigenvalues.size)

    if positive_eigenvalues.size > 0:
        # Divide the largest by the smallest effective positive value.
        minimum_positive_eigenvalue = float(positive_eigenvalues[0])
        effective_condition_number = float(
            maximum_eigenvalue
            / minimum_positive_eigenvalue
        )
    else:
        # No effective positive eigenvalue yields no finite condition.
        minimum_positive_eigenvalue = np.nan
        effective_condition_number = np.inf

    # Deficient rank makes the full matrix singular.
    if numerical_rank < n_redundancy_features:
        full_condition_number = np.inf
    else:
        full_condition_number = effective_condition_number

    # Flag deficient rank or effective condition above 1e8 as ill-conditioned.
    redundancy_matrix_is_ill_conditioned = bool(
        numerical_rank < n_redundancy_features
        or effective_condition_number > 1e8
    )

    # Print the main redundancy-matrix diagnostics.
    print(
        "AGRM redundancy matrix diagnostics | "
        f"method={redundancy_method} | "
        f"rank={numerical_rank}/"
        f"{n_redundancy_features} | "
        f"eig_min={minimum_eigenvalue:.3e} | "
        f"eig_min_positive="
        f"{minimum_positive_eigenvalue:.3e} | "
        f"eig_max={maximum_eigenvalue:.3e} | "
        f"effective_condition="
        f"{effective_condition_number:.3e} | "
        f"full_condition="
        f"{full_condition_number:.3e}"
    )

    # A clearly negative eigenvalue violates the convex problem's PSD need.
    if minimum_eigenvalue < -1e-10:
        raise ValueError(
            "AGRM redundancy matrix is not positive semidefinite; "
            f"minimum eigenvalue: {minimum_eigenvalue:.6e}."
        )

    # Warn about possible numerical instability without stopping.
    if redundancy_matrix_is_ill_conditioned:
        warnings.warn(
            "AGRM redundancy matrix may be ill-conditioned: "
            f"rank={numerical_rank}/"
            f"{n_redundancy_features}, "
            "effective_condition="
            f"{effective_condition_number:.3e}. "
            "This may reduce numerical accuracy and destabilize "
            "electrode weights.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Run AGRM using raw MI scores. The wrapper applies L1 normalization.
    # top_t=None retains all weights.
    agrm_result = feature_selection_agrm_wrapper(
        A=redundancy_matrix,
        s=score_raw,
        top_t=None,
        score_direction="higher",
        outer_max_iter=outer_max_iter,
        outer_tol=outer_tol,
        slsqp_max_iter=slsqp_max_iter,
        slsqp_ftol=slsqp_ftol,
        kkt_tol=kkt_tol,
        constraint_tol=constraint_tol,
    )

    # Ensure the result has a diagnostics dictionary.
    if agrm_result.info is None:
        agrm_result.info = {}

    # Record the redundancy method actually used.
    agrm_result.info["redundancy_method"] = redundancy_method

    # Save matrix diagnostics for later numerical-stability checks.
    agrm_result.info["redundancy_matrix_diagnostics"] = {
        "n_features": n_redundancy_features,
        "numerical_rank": numerical_rank,
        "eigenvalue_tolerance": eigenvalue_tolerance,
        "minimum_eigenvalue": minimum_eigenvalue,
        "minimum_positive_eigenvalue": minimum_positive_eigenvalue,
        "maximum_eigenvalue": maximum_eigenvalue,
        "effective_condition_number": effective_condition_number,
        "full_condition_number": full_condition_number,
        "is_ill_conditioned": redundancy_matrix_is_ill_conditioned,
    }

    # Final AGRM z is the redundancy-adjusted electrode score.
    score_agrm = agrm_result.z

    # Keep actual prepared AGRM scores separate from raw MI.
    score_prepared = agrm_result.info["s_prepared"]

    # Rank raw MI descending with unique ranks starting at 1.
    rank_raw = rank_array(score_raw, ascending=False, start=1)

    # Rank AGRM descending and average ranks for near ties.
    rank_agrm = rank_array_with_ties(
        score_agrm,
        ascending=False,
        start=1,
    )

    # Produce final unique ranks using AGRM then raw MI descending.
    rank_final, _ = rank_by_primary_then_secondary(
        primary=score_agrm,
        secondary=score_raw,
        start=1,
    )

    # Each row is one electrode. Lower ranks and higher mapped scores
    # indicate greater importance.
    result_df = pd.DataFrame(
        {
            "ch_names": channel_names,
            "redundancy_method": redundancy_method,
            "score_raw": score_raw,
            "score_prepared": score_prepared,
            "score_agrm": score_agrm,
            "rank_raw": rank_raw,
            "rank_agrm": rank_agrm,
            "rank_final": rank_final,
            "rank_raw_score": rank_to_importance_score(rank_raw),
            "rank_agrm_score": rank_to_importance_score(rank_agrm),
            "rank_final_score": rank_to_importance_score(rank_final),
        }
    )

    # Return the export-ready electrode table and detailed AGRMResult.
    return result_df, agrm_result


#%% AGRM-based group-level electrode ranking

def build_subject_electrode_matrix(
    all_results: pd.DataFrame,
    *,
    score_column: str = "rank_final_score",
    subject_column: str = "subject",
    electrode_column: str = "ch_names",
    reference_channels: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Convert long-form results to a subject-by-common-electrode matrix.

    Find electrodes shared by all subjects and place their scores in
    a matrix. Rows follow first appearance in all_results. Columns are
    sorted by name unless reference_channels supplies their order and
    restricts the included shared electrodes.

    Args:
        all_results: Long-form table with one electrode score per row
            and at least one subject.
        score_column: Column holding score values.
        subject_column: Subject identifier column.
        electrode_column: Electrode name column.
        reference_channels: Optional channel order, usually from MNE
            Info. Shared electrodes absent from this list are omitted.

    Returns:
        Float score table indexed by subject and retained shared
        electrodes, with the row and column order described above.

    Raises:
        ValueError: If required columns are missing, pairs are duplicated,
            no electrodes are shared, or the matrix has missing values.
    """
    # Confirm all three columns needed for pivoting exist.
    required = {subject_column, electrode_column, score_column}
    missing = required - set(all_results.columns)
    if missing:
        raise ValueError(f"Result table lacks columns: {sorted(missing)}")

    # Each subject-electrode pair must have one record.
    duplicate_count = all_results.duplicated(
        [subject_column, electrode_column]
    ).sum()
    if duplicate_count:
        raise ValueError(
            f"Duplicate subject-electrode rows: {duplicate_count}."
        )

    # Record subjects in order of first appearance.
    subject_order = pd.unique(all_results[subject_column]).tolist()

    # Collect each subject's electrode names.
    channel_sets = [
        set(group[electrode_column])
        for _, group in all_results.groupby(subject_column, sort=False)
    ]

    # Intersect electrode sets across all subjects.
    common_channels = set.intersection(*channel_sets)
    if not common_channels:
        raise ValueError("No electrodes are shared by all subjects.")

    # Sort all shared electrodes by name by default.
    if reference_channels is None:
        channel_order = sorted(common_channels)
    else:
        # Retain shared electrodes in reference-list order.
        channel_order = [
            channel
            for channel in reference_channels
            if channel in common_channels
        ]

    # Pivot long-form records to a subject-by-electrode score table.
    matrix = all_results.pivot(
        index=subject_column,
        columns=electrode_column,
        values=score_column,
    )

    # Set row and column order and keep selected shared electrodes.
    matrix = matrix.reindex(index=subject_order, columns=channel_order)

    # Missing scores for shared electrodes require input inspection.
    if matrix.isna().any().any():
        raise ValueError("Shared-electrode matrix has missing scores.")

    # Convert all matrix values to floats.
    return matrix.astype(float)


def summarize_group_importance(
    all_results: pd.DataFrame,
    *,
    subject_column: str = "subject",
    electrode_column: str = "ch_names",
) -> pd.DataFrame:
    """Summarize importance scores and ranks across subjects by electrode.

    Group long-form results by electrode. Calculate mean rank scores,
    mean and median final rank, spread of final-rank scores, and the
    number of subjects contributing each electrode.

    Round mean, median, and SD scores to RANK_SORT_DECIMALS for
    comparison. Rank by mean descending, then median descending,
    then SD ascending. Electrodes tied on all three comparison
    keys share average ranks.

    Electrode coverage need not be complete across subjects; n_subjects
    reflects actual contributions.

    Args:
        all_results: Combined long-form subject results with electrode,
            subject, score, and rank columns.
        subject_column: Subject ID column for distinct-subject counts.
        electrode_column: Electrode name column for grouping.

    Returns:
        Group summary with one row per electrode, sorted by group_rank
        and indexed consecutively. A single record has pandas std NaN.

    Raises:
        KeyError: If grouping or aggregation columns are missing.
    """
    # Aggregate subject records into one row per electrode.
    summary = (
        all_results.groupby(electrode_column)
        .agg(
            # Mean mapped raw-MI rank score across subjects.
            mean_rank_raw_score=("rank_raw_score", "mean"),

            # Mean mapped AGRM rank score across subjects.
            mean_rank_agrm_score=("rank_agrm_score", "mean"),

            # Mean and median final unique ranks.
            mean_rank_final=("rank_final", "mean"),
            median_rank_final=("rank_final", "median"),

            # Mean, median, and standard deviation of mapped final ranks.
            mean_rank_final_score=("rank_final_score", "mean"),
            median_rank_final_score=("rank_final_score", "median"),
            std_rank_final_score=("rank_final_score", "std"),

            # Number of distinct subjects with this electrode result.
            n_subjects=(subject_column, "nunique"),
        )
        .reset_index()
    )

    # Compare rounded mean descending, rounded median descending,
    # then rounded sample SD ascending.
    priority_columns = [
        "mean_rank_final_score",
        "median_rank_final_score",
        "std_rank_final_score",
    ]
    comparison = summary[priority_columns].round(RANK_SORT_DECIMALS)

    if comparison[priority_columns[:2]].isna().any().any():
        raise ValueError("Mean or median final-rank score is missing.")

    # One contributing subject has undefined sample SD.
    # Put undefined SD last when mean and median tie.
    comparison["std_rank_final_score"] = (
        comparison["std_rank_final_score"].fillna(np.inf)
    )

    # Electrode name determines order only after all three keys tie.
    order = comparison.assign(
        _electrode_name=summary[electrode_column].astype(str)
    ).sort_values(
        priority_columns + ["_electrode_name"],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).index

    summary = summary.loc[order].reset_index(drop=True)
    comparison = comparison.loc[order].reset_index(drop=True)

    # A complete three-key tie shares the average occupied position.
    comparison["_position"] = np.arange(1, len(summary) + 1, dtype=float)
    summary["group_rank"] = comparison.groupby(
        priority_columns, sort=False
    )["_position"].transform("mean")

    return summary


def load_subject_results_for_condition(
    *,
    scores_dir: Path,
    sub_list: list[int],
    condition_name: str,
) -> pd.DataFrame:
    """Load and concatenate subject electrode scores for one condition.

    Read each subject's Step 5 CSV in sub_list order. Check required
    fields and duplicate subject-electrode rows before concatenating.

    Fill a missing subject column with the current subject ID; otherwise
    retain the file's values.

    Args:
        scores_dir: Directory containing subject CSV files.
        sub_list: Subject IDs to load; at least one is expected. Each
            maps to ``sub{sub_i:02d}_{condition_name}_results.csv``.
        condition_name: Condition name used in each filename.

    Returns:
        Long-form DataFrame with one subject-electrode record per row,
        files in sub_list order, and a new consecutive row index.

    Raises:
        FileNotFoundError: If a subject result file is missing.
        ValueError: If required fields are missing or a file contains
            duplicate subject-electrode records.
    """
    # Accumulate tables in sub_list order.
    subject_results = []

    for sub_i in sub_list:
        # Build the Step 5 path for this condition and subject.
        result_path = (
            scores_dir
            / f"sub{sub_i:02d}_{condition_name}_results.csv"
        )

        # Stop and report the path if a subject file is missing.
        if not result_path.exists():
            raise FileNotFoundError(
                f"Missing Step 5 subject result: {result_path}"
            )

        # Read this file's per-electrode records.
        subject_df = pd.read_csv(result_path)

        # Add the current subject ID only if its column is absent.
        if "subject" not in subject_df.columns:
            subject_df["subject"] = sub_i

        # Define columns needed for group summaries and rank agreement.
        required_columns = {
            "subject",
            "ch_names",
            "rank_raw_score",
            "rank_agrm_score",
            "rank_final",
            "rank_final_score",
        }

        # Find missing required columns in this file.
        missing_columns = required_columns - set(subject_df.columns)

        if missing_columns:
            raise ValueError(
                f"{result_path.name} lacks required columns: "
                f"{sorted(missing_columns)}"
            )

        # Check for one record per subject-electrode pair in this file.
        duplicate_count = subject_df.duplicated(
            ["subject", "ch_names"]
        ).sum()

        if duplicate_count:
            raise ValueError(
                f"{result_path.name} has duplicate subject-electrode rows: "
                f"{duplicate_count}"
            )

        # Retain this table until all files are ready to concatenate.
        subject_results.append(subject_df)

    # Concatenate rows and rebuild a consecutive integer index.
    all_results = pd.concat(subject_results, ignore_index=True)

    return all_results


def build_rank_final_matrix(
    all_results: pd.DataFrame,
    subject_column: str = "subject",
    electrode_column: str = "ch_names",
    rank_column: str = "rank_final",
) -> pd.DataFrame:
    """Build a subject-by-common-electrode rank matrix for Kendall's W.

    Pivot long-form ranks, drop electrodes missing a rank for any
    subject, then rerank each subject's retained electrodes:

        new_rank = rankdata(shared_electrode_ranks, method="average")

    Cells contain recomputed average ranks, which may differ from the
    original rank_final values. Ties receive averaged occupied positions.

    Args:
        all_results: Long-form electrode ranks for multiple subjects.
        subject_column: Subject ID column.
        electrode_column: Electrode name column.
        rank_column: Rank column to transform.

    Returns:
        Float DataFrame with one row per subject and one column per
        shared electrode. Cells are recomputed average ranks; index
        names are subject and electrode.

    Raises:
        ValueError: If no shared electrode remains, ranks are nonfinite,
            all retained ranks match for a subject, or pivot finds
            duplicate subject-electrode pairs.
    """
    # Pivot long-form records: subjects are rows, electrodes are columns.
    matrix = all_results.pivot(
        index=subject_column,
        columns=electrode_column,
        values=rank_column,
    )

    # Drop electrodes missing a rank for any subject.
    matrix = matrix.dropna(axis=1, how="any")

    # An empty subject or electrode set cannot form a rank matrix.
    if matrix.empty:
        raise ValueError("No electrodes are shared by all subjects.")

    # Count the shared electrodes retained.
    n_electrodes = matrix.shape[1]

    # Convert ranks to floats and allocate recomputed average ranks.
    rank_values = matrix.to_numpy(dtype=float)
    average_rank_values = np.empty_like(rank_values)

    # Rerank each subject within the retained shared electrodes.
    for row_index, (subject, values) in enumerate(
        zip(matrix.index, rank_values)
    ):
        # Ranks must be finite.
        if not np.isfinite(values).all():
            raise ValueError(
                f"Subject {subject} rank_final contains NaN or Inf."
            )

        # Identical ranks provide no ordering information.
        if np.unique(values).size < 2:
            raise ValueError(
                f"Subject {subject} gave all {n_electrodes} electrodes "
                "the same rank."
            )

        # Smaller values rank first; ties average occupied positions.
        average_rank_values[row_index] = rankdata(
            values,
            method="average",
        )

    # Floats accommodate tied ranks such as 1.5.
    matrix = pd.DataFrame(
        average_rank_values,
        index=matrix.index.copy(),
        columns=matrix.columns.copy(),
    )

    # Label the row and column indices explicitly.
    matrix.index.name = "subject"
    matrix.columns.name = "electrode"

    return matrix


#%% Group-level scalp ROI importance

def classify_eeg_region(ch_name):
    """Assign an electrode to a predefined scalp region by name.

    Uppercase the name and match it to the sets below. Left and right
    temporal regions have separate labels; unmatched names return
    the string ``"None"``.

    Region definitions are based on:
    [1] P. De Sanctis et al., "Early sensory-perceptual processing
    deficits for
    affectively valenced inputs are more pronounced in schizophrenia patients
    with a history of violence than in their non-violent peers," (in eng),
    Soc Cogn Affect Neurosci, vol. 8, no. 6, pp. 678-87, Aug 2013,
    doi: 10.1093/scan/nss052.
    [2]	G. Alba, J. Vila, J. G. V. Miranda, P. Montoya, and M. A. Muñoz,
    "Tonic pain reduces autonomic responses and EEG functional connectivity
    elicited by affective stimuli," Psychophysiology, vol. 59, no. 7,
    p. e14018, 2022/07/01 2022, doi: https://doi.org/10.1111/psyp.14018.

    Args:
        ch_name: Electrode name; matching is case-insensitive.

    Returns:
        Region label: ``"Frontal"``, ``"Central"``, ``"Left Temporal"``,
        ``"Right Temporal"``, ``"Parietal"``, ``"Occipital"``, or
        ``"None"``.
    """
    # Uppercase so names such as "Fz" and "FZ" match the same electrode.
    ch = ch_name.upper()

    # Frontal electrodes.
    frontal = {
        "FP1", "FPZ", "FP2",
        "AF7", "AF3", "AFZ", "AF4", "AF8",
        "F9", "F7", "F5", "F3", "F1", "FZ",
        "F2", "F4", "F6", "F8", "F10",
    }

    # Central electrodes, including FC and C series.
    central = {
        "FC5", "FC3", "FC1", "FCZ",
        "FC2", "FC4", "FC6",
        "C5", "C3", "C1", "CZ",
        "C2", "C4", "C6",
    }

    # Left temporal electrodes.
    left_temporal = {
        "FT9", "FT7", "T9", "T7", "TP9", "TP7",
    }

    # Right temporal electrodes.
    right_temporal = {
        "FT8", "FT10", "T8", "T10", "TP8", "TP10",
    }

    # Parietal electrodes, including CP and P series.
    parietal = {
        "CP5", "CP3", "CP1", "CPZ",
        "CP2", "CP4", "CP6",
        "P9", "P7", "P5", "P3", "P1", "PZ",
        "P2", "P4", "P6", "P8", "P10",
    }

    # Occipital electrodes, including PO and O series.
    occipital = {
        "PO9", "PO7", "PO5","PO3", "POZ",
        "PO4", "PO6", "PO8", "PO10",          
        "O9", "O1", "OZ", "O2", "O10",
    }

    # Check sets in order and return the corresponding region.
    if ch in frontal:
        return "Frontal"

    elif ch in central:
        return "Central"

    elif ch in left_temporal:
        return "Left Temporal"

    elif ch in right_temporal:
        return "Right Temporal"

    elif ch in parietal:
        return "Parietal"

    elif ch in occipital:
        return "Occipital"

    # Keep an unmatched electrode under a string label for grouping.
    else:
        return "None"


def summarize_roi_importance(
    classic_summary,
    score_column="mean_rank_final_score",
):
    """Summarize electrode importance by scalp region.

    Add an ``ROI`` label to each electrode row, then count records and
    compute total and mean importance by region. Unmatched electrodes
    are grouped under ``"None"``.

    Args:
        classic_summary: Electrode-level table with ``ch_names`` and
            the requested score column; one record per row.
        score_column: Column used for regional score totals and means.

    Returns:
        Pair ``(roi_summary, df)``:

        - ``roi_summary`` has one row per region, with record count,
          total score, and mean score.
        - ``df`` is a copy of the input with an ``ROI`` column.

        ``Num_of_electrodes`` counts nonmissing ``ch_names`` records;
        repeated names are not deduplicated.

    Raises:
        KeyError: If ``ch_names`` or the score column is missing.
    """
    # Copy the input so adding ROI does not modify the caller's table.
    df = classic_summary.copy()

    # Assign a region from each electrode name.
    df["ROI"] = df["ch_names"].apply(classify_eeg_region)

    # Aggregate record count, score total, and mean by region.
    roi_summary = (
        df
        .groupby("ROI")
        .agg(
            Num_of_electrodes=("ch_names", "count"),
            Total_importance=(score_column, "sum"),
            Mean_importance=(score_column, "mean"),
        )
        .reset_index()
    )

    # Return the regional summary and ROI-labeled electrode details.
    return roi_summary, df

#%% Kendall's W electrode agreement and related statistics

def prepare_kendall_rank_matrix(
    rank_matrix: np.ndarray | pd.DataFrame,
) -> np.ndarray:
    """Validate a rank matrix and convert each subject's ranks to means.

    Each row is a subject and each column an electrode. Apply
    ``rankdata(method="average")`` by row: smaller values get better
    ranks and ties share the average of occupied positions.

    Args:
        rank_matrix: Rank matrix of shape ``(n_subjects, n_electrodes)``.

    Returns:
        Float matrix of the same shape with average ranks by subject.

    Raises:
        ValueError: If input is not finite and 2D, there are fewer than
            two subjects or electrodes, or a subject gives all equal ranks.
    """
    # Convert to floats for validation and row-wise average ranks.
    ranks = np.asarray(rank_matrix, dtype=float)

    # Kendall's W requires a subject-by-electrode matrix.
    if ranks.ndim != 2:
        raise ValueError(
            "rank_matrix must be 2D with shape "
            "(n_subjects, n_electrodes)."
        )
    if not np.isfinite(ranks).all():
        raise ValueError("rank_matrix contains NaN or Inf.")

    # Agreement needs at least two subjects and two electrodes.
    n_subjects, n_electrodes = ranks.shape
    if n_subjects < 2:
        raise ValueError("Kendall's W needs at least 2 subjects.")
    if n_electrodes < 2:
        raise ValueError("Kendall's W needs at least 2 electrodes.")

    # Preserve row and column positions while reranking each subject.
    average_ranks = np.empty_like(ranks, dtype=float)
    for subject_index, subject_ranks in enumerate(ranks):
        # Identical ranks provide no ordering for this subject.
        if np.unique(subject_ranks).size < 2:
            raise ValueError(
                f"Subject {subject_index} gave all electrodes the same "
                "rank, providing no usable ordering."
            )

        # Rank small to large and average positions for ties.
        average_ranks[subject_index] = rankdata(
            subject_ranks,
            method="average",
        )

    return average_ranks


def compute_kendalls_w_from_average_ranks(
    average_ranks: np.ndarray,
) -> dict:
    """Compute tie-corrected Kendall's W and approximate significance.

    Reference: [1] P. Legendre, "Species associations: the Kendall
    coefficient
    of concordance revisited," Journal of Agricultural, Biological, and 
    Environmental Statistics, vol. 10, no. 2, pp. 226-245, 2005/06/01 2005, 
    doi: 10.1198/108571105X46642.

    Let m be subjects, n electrodes, and r_ij the average rank given by
    subject i to electrode j. Compute:

    1. Electrode rank sums: ``R_j = sum_i r_ij``.
    2. Expected mean rank sum: ``R_bar = m(n + 1) / 2``.
    3. Squared deviations: ``S = sum_j (R_j - R_bar)²``.
    4. Tie correction: ``T = sum_i sum_g (t_ig³ - t_ig)``, where
       t_ig is the size of subject i's gth tie group.
    5. Concordance coefficient:
       ``W = 12S / [m²(n³ - n) - mT]``。

    Then compute ``chi_square = m(n - 1)W`` and approximate p_value from
    the chi-square survival function with n - 1 degrees of freedom.

    Args:
        average_ranks: Average-rank matrix of shape ``(m, n)``, usually
            from ``prepare_kendall_rank_matrix``; not revalidated here.

    Returns:
        Subject and electrode counts, W, chi-square statistic, degrees
        of freedom, approximate p-value, and tie-group statistics.

    Raises:
        ValueError: If the tie-corrected denominator is nonpositive.
        RuntimeError: If W is outside [0, 1] beyond numerical tolerance.
    """
    # m is subjects and n is electrodes.
    n_subjects, n_electrodes = average_ranks.shape

    # R_j sums average ranks across subjects for each electrode.
    rank_sums = np.sum(average_ranks, axis=0)

    # R_bar is the expected mean rank sum m(n + 1) / 2.
    mean_rank_sum = n_subjects * (n_electrodes + 1) / 2.0

    # S measures squared deviations from the expected rank sum.
    squared_deviation_sum = float(
        np.sum((rank_sums - mean_rank_sum) ** 2)
    )

    # Track tie correction, subjects with ties, and tie groups.
    total_tie_correction = 0.0
    n_subjects_with_ties = 0
    n_tie_groups = 0

    for subject_ranks in average_ranks:
        # Count electrodes at each distinct rank for this subject.
        _, group_sizes = np.unique(subject_ranks, return_counts=True)

        # A tie group contains at least two electrodes.
        tied_group_sizes = group_sizes[group_sizes > 1]

        if tied_group_sizes.size:
            n_subjects_with_ties += 1
            n_tie_groups += int(tied_group_sizes.size)

            # Add t cubed minus t for each tie group.
            total_tie_correction += float(
                np.sum(tied_group_sizes**3 - tied_group_sizes)
            )

    # Tie-corrected denominator: m²(n³ - n) - mT.
    denominator = (
        n_subjects**2 * (n_electrodes**3 - n_electrodes)
        - n_subjects * total_tie_correction
    )
    if denominator <= 0.0:
        raise ValueError(
            "Kendall's W is undefined: tie-corrected denominator is "
            "nonpositive."
        )

    # Tie-corrected Kendall's W = 12S / denominator.
    kendalls_w = 12.0 * squared_deviation_sum / denominator

    # Allow only tiny roundoff excursions, then clip to [0, 1].
    numerical_tolerance = 1e-10
    if (kendalls_w < -numerical_tolerance
        or kendalls_w > 1.0 + numerical_tolerance
    ):
        raise RuntimeError(
            f"Kendall's W is outside its theoretical range: "
            f"W={kendalls_w:.12g}."
        )
    kendalls_w = float(np.clip(kendalls_w, 0.0, 1.0))

    # Approximate significance with chi-square m(n - 1)W and df n - 1.
    chi_square = n_subjects * (n_electrodes - 1) * kendalls_w
    degrees_of_freedom = n_electrodes - 1

    # The survival function gives the approximate right-tail p-value.
    p_value = float(stats.chi2.sf(chi_square, degrees_of_freedom))

    return {
        "n_subjects": int(n_subjects),
        "n_electrodes": int(n_electrodes),
        "kendalls_w": kendalls_w,
        "chi_square": float(chi_square),
        "df": int(degrees_of_freedom),
        "p_value": p_value,
        "tie_correction_applied": bool(total_tie_correction > 0.0),
        "n_subjects_with_ties": int(n_subjects_with_ties),
        "n_tie_groups": int(n_tie_groups),
        "total_tie_correction": float(total_tie_correction),
    }


def compute_kendalls_w_inference(
    rank_matrix: np.ndarray | pd.DataFrame,
    *,
    n_permutations: int = 10000,
    random_state: int = 42,
) -> dict:
    """Compute Kendall's W and test electrode-rank agreement by subject.

    Convert each subject's ranks to average ranks, then compute observed
    W. Each permutation shuffles electrode ranks within each subject,
    preserving rank values and ties while breaking electrode alignment
    across subjects.
    Reference: [1] B. Phipson and G. K. Smyth,
    "Permutation P-values should never
    be zero: calculating exact P-values when permutations are randomly drawn,
    " (in eng), Stat Appl Genet Mol Biol, vol. 9, p. Article39,
    2010, doi: 10.2202/1544-6115.1585.


    With observed W_obs and B permuted values W_b, the right-tail
    permutation p-value uses a plus-one correction:

        ``p = [1 + sum_b I(W_b >= W_obs)] / (B + 1)``

    The result also includes a chi-square p-value for comparison.

    Args:
        rank_matrix: Subject-by-electrode ranks of shape
            ``(n_subjects, n_electrodes)``.
        n_permutations: Number of independent permutations; at least 1.
        random_state: Integer seed for this function's permutation RNG.

    Returns:
        Observed W, tie corrections, chi-square approximation,
        permutation p-value, and mean and sample standard deviation of
        permuted W. With one permutation, sample std is NaN.

    Raises:
        ValueError: If the rank matrix is invalid or n_permutations < 1.
        RuntimeError: If W exceeds its theoretical range beyond
            numerical tolerance.
    """
    # Validate input and compute tie-aware average ranks per subject.
    ranks = prepare_kendall_rank_matrix(rank_matrix)

    # At least one permutation is needed for a permutation p-value.
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1.")

    # Compute observed W and the dimensions needed for permutation.
    observed_result = compute_kendalls_w_from_average_ranks(ranks)
    observed_w = float(observed_result["kendalls_w"])
    n_subjects = int(observed_result["n_subjects"])
    n_electrodes = int(observed_result["n_electrodes"])

    # Derive a dedicated permutation RNG from the supplied seed.
    seed_sequence = np.random.SeedSequence(int(random_state))
    permutation_seed = seed_sequence.spawn(1)[0]
    permutation_rng = np.random.default_rng(permutation_seed)

    # Allocate permuted W values and a rank matrix for each shuffle.
    permutation_w = np.empty(n_permutations, dtype=float)
    permuted_ranks = np.empty_like(ranks)

    for permutation_index in range(n_permutations):
        for subject_index in range(n_subjects):
            # Shuffle each subject independently, preserving tie sizes.
            permuted_ranks[subject_index] = permutation_rng.permutation(
                ranks[subject_index]
            )

        # Recompute W for the shuffled subject-by-electrode matrix.
        permutation_w[permutation_index] = (
            compute_kendalls_w_from_average_ranks(permuted_ranks)[
                "kendalls_w"
            ]
        )

    # Count permuted W at least as large as observed and add one.
    permutation_p_value = float(
        (1 + np.count_nonzero(permutation_w >= observed_w))
        / (n_permutations + 1)
    )

    # Return observed statistics, both p-values, and permutation summary.
    return {
        "n_subjects": n_subjects,
        "n_electrodes": n_electrodes,
        "kendalls_w": observed_w,
        "tie_correction_applied": bool(
            observed_result["tie_correction_applied"]
        ),
        "n_subjects_with_ties": int(
            observed_result["n_subjects_with_ties"]
        ),
        "n_tie_groups": int(observed_result["n_tie_groups"]),
        "total_tie_correction": float(
            observed_result["total_tie_correction"]
        ),
        "chi_square": float(observed_result["chi_square"]),
        "df": int(observed_result["df"]),
        "p_value_chi_square": float(observed_result["p_value"]),
        "n_permutations": int(n_permutations),
        "p_value_permutation": permutation_p_value,
        "permutation_w_mean": float(np.mean(permutation_w)),
        "permutation_w_std": float(np.std(permutation_w, ddof=1)),
    }











