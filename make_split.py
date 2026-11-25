"""
make_split.py

Create a subject-independent train / validation / test split from the
UCI HAR Dataset ("Human Activity Recognition Using Smartphones").

Why subject-independent?
If windows from the same person appear in both training and validation/test,
a model can memorize that person's walking style instead of learning general
activity patterns. Keeping each subject in only ONE split prevents data leakage.

Outputs:
    har_split.npz - compressed NumPy archive containing:
        X_train, X_val, X_test          : (n, 561) engineered features (float32)
        Xraw_train, Xraw_val, Xraw_test : (n, 128, 9) raw sensor signals (float32)
        y_train, y_val, y_test          : (n,) activity labels 0..5 (int64)
        subj_train, subj_val, subj_test : (n,) subject IDs (int64)
"""

from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit


# Path to the unzipped dataset folder (expected in the same directory as this script,
# or adjust DATA_DIR if your folder is stored elsewhere).
DATA_DIR = Path("UCI HAR Dataset")

# Output file that the whole team will share.
OUTPUT_FILE = Path("har_split.npz")

# The 9 raw inertial signal channels recorded at 50 Hz over 2.56s windows (128 samples).
# Using an explicit list guarantees train and test stack channels in the exact same order.
SIGNAL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]


def load_activity_labels(data_dir: Path) -> dict[int, str]:
    """
    Read activity_labels.txt and map 0-based class indices (0..5) to activity names.

    In the original files, labels are 1..6 (e.g., "1 WALKING").
    We subtract 1 so labels are 0..5, which most ML libraries (PyTorch, Keras, etc.) expect.
    """
    label_map: dict[int, str] = {}
    labels_path = data_dir / "activity_labels.txt"

    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_id_str, name = line.split(maxsplit=1)
            zero_based_id = int(raw_id_str) - 1  # Convert 1..6 -> 0..5
            label_map[zero_based_id] = name

    return label_map


def load_raw_signals(data_dir: Path, split_name: str) -> np.ndarray:
    """
    Load the 9 Inertial Signals text files for a split ('train' or 'test')
    and stack them into a 3D array of shape (n_windows, 128, 9).
    """
    signals_dir = data_dir / split_name / "Inertial Signals"
    channels = []

    for signal in SIGNAL_NAMES:
        file_path = signals_dir / f"{signal}_{split_name}.txt"
        # Each file has shape (n_windows, 128)
        arr = np.loadtxt(file_path, dtype=np.float32)
        channels.append(arr)

    # Stack along the last axis -> shape (n_windows, 128, 9)
    return np.stack(channels, axis=-1)


def load_official_split(data_dir: Path, split_name: str):
    """
    Load features (X), raw signals (Xraw), 0-based labels (y), and subject IDs (subj)
    for either the official 'train' or 'test' folder.
    """
    split_dir = data_dir / split_name

    # 561 engineered time/frequency-domain features per window
    X = np.loadtxt(split_dir / f"X_{split_name}.txt", dtype=np.float32)

    # Raw 128-timestep x 9-channel sensor windows
    Xraw = load_raw_signals(data_dir, split_name)

    # Activity labels: original files use 1..6, convert to 0..5 for modeling
    y_raw = np.loadtxt(split_dir / f"y_{split_name}.txt", dtype=np.int64)
    y = y_raw - 1

    # Subject ID for each window (integers 1..30)
    subj = np.loadtxt(split_dir / f"subject_{split_name}.txt", dtype=np.int64)

    # Basic sanity check: all arrays for this split must have the same number of windows
    n_windows = X.shape[0]
    assert Xraw.shape == (n_windows, 128, 9), f"Unexpected Xraw shape: {Xraw.shape}"
    assert y.shape == (n_windows,), f"Unexpected y shape: {y.shape}"
    assert subj.shape == (n_windows,), f"Unexpected subj shape: {subj.shape}"

    return X, Xraw, y, subj


def verify_no_subject_overlap(subj_train: np.ndarray, subj_val: np.ndarray, subj_test: np.ndarray) -> None:
    """
    Assert that no subject appears in more than one split.
    """
    train_set = set(subj_train.tolist())
    val_set = set(subj_val.tolist())
    test_set = set(subj_test.tolist())

    assert train_set.isdisjoint(val_set), f"Overlap between train and val: {train_set & val_set}"
    assert train_set.isdisjoint(test_set), f"Overlap between train and test: {train_set & test_set}"
    assert val_set.isdisjoint(test_set), f"Overlap between val and test: {val_set & test_set}"


def print_summary_table(
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    activity_names: dict[int, str],
) -> None:
    """
    Print a formatted summary table showing subject IDs, window counts,
    and per-activity class counts for train, validation, and test sets.

    Args:
        splits: dict mapping split name -> (y_array, subj_array)
        activity_names: dict mapping 0..5 -> activity name string
    """
    class_ids = sorted(activity_names.keys())

    print("\n" + "=" * 95)
    print("SUBJECT-INDEPENDENT SPLIT SUMMARY")
    print("=" * 95)

    # 1. Print subject IDs and window counts table
    header = f"{'Split':<12} | {'# Subjects':<10} | {'# Windows':<10} | {'Subject IDs'}"
    print(header)
    print("-" * 95)

    total_subjects = 0
    total_windows = 0
    for split_name, (y_arr, subj_arr) in splits.items():
        unique_subj = sorted(np.unique(subj_arr).tolist())
        total_subjects += len(unique_subj)
        total_windows += len(y_arr)
        subj_str = ", ".join(str(s) for s in unique_subj)
        print(f"{split_name:<12} | {len(unique_subj):<10} | {len(y_arr):<10} | {subj_str}")

    print("-" * 95)
    print(f"{'Total':<12} | {total_subjects:<10} | {total_windows:<10} |")
    print()

    # 2. Print class counts per set table
    print("CLASS COUNTS PER SET (Labels 0-5)")
    print("-" * 95)
    class_header = f"{'Label':<6} | {'Activity':<20} | {'Train':>10} | {'Validation':>10} | {'Test':>10} | {'Total':>10}"
    print(class_header)
    print("-" * 95)

    for cid in class_ids:
        train_cnt = int(np.sum(splits["Train"][0] == cid))
        val_cnt = int(np.sum(splits["Validation"][0] == cid))
        test_cnt = int(np.sum(splits["Test"][0] == cid))
        row_total = train_cnt + val_cnt + test_cnt
        print(
            f"{cid:<6} | {activity_names[cid]:<20} | "
            f"{train_cnt:>10} | {val_cnt:>10} | {test_cnt:>10} | {row_total:>10}"
        )

    print("-" * 95)
    print(
        f"{'All':<6} | {'TOTAL WINDOWS':<20} | "
        f"{len(splits['Train'][0]):>10} | {len(splits['Validation'][0]):>10} | "
        f"{len(splits['Test'][0]):>10} | {total_windows:>10}"
    )
    print("=" * 95 + "\n")


def main() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found at '{DATA_DIR.resolve()}'. "
            "Make sure the 'UCI HAR Dataset' folder is in the current working directory."
        )

    # Step 1: Load activity label mapping (1..6 mapped to 0..5)
    activity_names = load_activity_labels(DATA_DIR)
    print("Loaded activity labels (converted to 0-5):")
    for idx, name in sorted(activity_names.items()):
        print(f"  {idx}: {name}")

    # Step 2: Load official train and test splits
    print("\nLoading official training and test sets...")
    X_train_full, Xraw_train_full, y_train_full, subj_train_full = load_official_split(DATA_DIR, "train")
    X_test, Xraw_test, y_test, subj_test = load_official_split(DATA_DIR, "test")

    # Step 3: Split official training set into train and validation BY SUBJECT.
    # GroupShuffleSplit ensures all windows from a given subject stay together
    # in either train or validation (never split across both).
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(gss.split(X_train_full, y_train_full, groups=subj_train_full))

    X_train, X_val = X_train_full[train_idx], X_train_full[val_idx]
    Xraw_train, Xraw_val = Xraw_train_full[train_idx], Xraw_train_full[val_idx]
    y_train, y_val = y_train_full[train_idx], y_train_full[val_idx]
    subj_train, subj_val = subj_train_full[train_idx], subj_train_full[val_idx]

    # Step 4: Assert there is strictly zero subject overlap between any pair of sets
    verify_no_subject_overlap(subj_train, subj_val, subj_test)
    print("Subject independence check passed: zero overlap across train, validation, and test.")

    # Step 5: Print summary tables of subject IDs, window counts, and class counts
    splits_for_table = {
        "Train": (y_train, subj_train),
        "Validation": (y_val, subj_val),
        "Test": (y_test, subj_test),
    }
    print_summary_table(splits_for_table, activity_names)

    # Step 6: Save all arrays to a single compressed .npz file for the whole team
    np.savez_compressed(
        OUTPUT_FILE,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        Xraw_train=Xraw_train,
        Xraw_val=Xraw_val,
        Xraw_test=Xraw_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        subj_train=subj_train,
        subj_val=subj_val,
        subj_test=subj_test,
    )
    print(f"Saved split successfully to '{OUTPUT_FILE.resolve()}'.")


if __name__ == "__main__":
    main()
