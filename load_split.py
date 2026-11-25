"""
load_split.py

Short helper showing teammates how to load har_split.npz in two lines.
Run this script after running make_split.py to verify your shapes,
or copy the two lines into your own model training script.
"""

import numpy as np

# --- Load the shared split in two lines ---
data = np.load("har_split.npz")
X_train, X_val, X_test, y_train, y_val, y_test = data["X_train"], data["X_val"], data["X_test"], data["y_train"], data["y_val"], data["y_test"]

# If your model uses the raw 128x9 sensor signals or subject IDs, load them the same way:
Xraw_train, Xraw_val, Xraw_test = data["Xraw_train"], data["Xraw_val"], data["Xraw_test"]
subj_train, subj_val, subj_test = data["subj_train"], data["subj_val"], data["subj_test"]

if __name__ == "__main__":
    # Quick check to print array shapes and label range
    print("Loaded har_split.npz successfully!")
    print(f"  Features (561): X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")
    print(f"  Raw signals:    Xraw_train={Xraw_train.shape}, Xraw_val={Xraw_val.shape}, Xraw_test={Xraw_test.shape}")
    print(f"  Labels (0-5):   y_train={y_train.shape}, y_val={y_val.shape}, y_test={y_test.shape}")
    print(f"  Subject IDs:    subj_train={subj_train.shape}, subj_val={subj_val.shape}, subj_test={subj_test.shape}")
