# File: config.py
# Author: IW Choi
# Created: 2025-06-26
# Description: Hyperparameter and path configuration

# --- Hyperparameters ---
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-4

# --- Dataset paths ---
DATASETS = {
    'dryad': r'G:/2025_MCP/1_Radionuclide/FastMCP/doi_10_7941_D1XC97__v20230530/spectra_train_val_test.h5',
    'topcoder' : r'G:_opendataset/unban_topcoder/cached_topcoder_full_0806.h5',
}
