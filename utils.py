def filter_by_snr(X, y, y_snr, threshold):
    """
    SNR 값이 threshold 이상인 샘플만 반환합니다.
    y_snr가 None이면 아무것도 하지 않음.
    """
    if y_snr is None or threshold is None:
        return X, y
    mask = y_snr >= threshold
    return X[mask], y[mask]

def filter_by_classes(X, y, classes):
    """
    지정한 classes에 해당하는 샘플만 남기고, label을 0~N-1로 재매핑합니다.
    """
    if not classes:
        return X, y
    mask = np.isin(y, classes)
    Xf, yf = X[mask], y[mask]
    mapping = {orig: i for i, orig in enumerate(classes)}
    yf = np.array([mapping[v] for v in yf], dtype=int)
    return Xf, yf
# -- utils.py --
"""Utility functions: dataset loading, config, and result saving."""

import os
import re
import numpy as np
import h5py
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split


from models import MLP, CNN, CNNDeep, CACNN, ConvAutoencoder, UrbanRadiationCNNMLP256, ResNet1D50

def load_preprocessing_config():
    """
    Return default preprocessing configuration.
    """
    return {
        'raw': True,
        'modwt': True,
        'poisson_dev': True,
        'snr_levels': [10, 20, 30],
        'bg_removal': [False, True],
    }


def load_radai_dataset(path: str):
    """
    RADAI 데이터(.npz) 경로에서 train/val/test 를 불러옵니다.
    train.npz, val.npz, test.npz 각 파일에 'X','y_label','y_snr'가 있어야 합니다.
    반환:
        X_tr, y_tr, y_snr_tr,
        X_va, y_va, y_snr_va,
        X_te, y_te, y_snr_te
    """
    def _load(split):
        f = np.load(os.path.join(path, f"{split}.npz"))
        return f["X"], f["y_label"], f["y_snr"]

    X_tr, y_tr, y_snr_tr = _load("train")
    X_va, y_va, y_snr_va = _load("val")
    X_te, y_te, y_snr_te = _load("test")
    return X_tr, y_tr, y_snr_tr, X_va, y_va, y_snr_va, X_te, y_te, y_snr_te


def load_topcoder_radiological_dataset(root_dir,
                                       val_size: float = 0.1,
                                       random_seed: int = 42):
    """
    Topcoder Urban Nuclear Detection Challenge 데이터 로더.
    root_dir/
      ├── training/           # 9,700 개의 run CSV
      ├── testing/            # 15,840 개의 run CSV
      ├── trainingAnswers.csv # RunID,SourceID,SourceTime
      └── scorer/
           └── answerkeyTesting.csv  # (optional) RunID,SourceID,SourceTime
    Returns:
      X_tr, y_tr, y_snr_tr,
      X_va, y_va, y_snr_va,
      X_te, y_te, y_snr_te
    """
    # 1) 레이블 맵 읽기 (train)
    train_ans = pd.read_csv(os.path.join(root_dir, 'trainingAnswers.csv'),
                            dtype={'RunID': str})
    train_map = dict(zip(train_ans['RunID'], train_ans['SourceID']))

    # (Optional) test 레이블이 scorer/에 있을 경우
    test_ans_file = os.path.join(root_dir, 'scorer', 'answerkeyTesting.csv')
    if os.path.exists(test_ans_file):
        test_ans = pd.read_csv(test_ans_file, dtype={'RunID': str})
        test_map = dict(zip(test_ans['RunID'], test_ans['SourceID']))
    else:
        test_map = None

    def _load_runs(run_dir, label_map):
        X, y = [], []
        for fn in sorted(os.listdir(run_dir)):
            if not fn.lower().endswith('.csv'):
                continue
            rid = os.path.splitext(fn)[0]
            lab = label_map.get(rid, 0)  # label_map이 없으면 background(0)
            # CSV 에 헤더( RunID,Time,Energy )가 있으므로 skip_header=1
            raw = np.genfromtxt(os.path.join(run_dir, fn),
                                delimiter=',', skip_header=1)
            # list-mode (time,energy) → 256채널 히스토그램
            if raw.ndim == 2 and raw.shape[1] == 2:
                energies = raw[:,1]
                spec, _ = np.histogram(energies,
                                       bins=256,
                                       range=(0, max(energies)+1))
            else:
                # 이미 binned 스펙트럼일 경우
                spec = raw.mean(axis=0) if raw.ndim>1 else raw
            X.append(spec)
            y.append(int(lab))
        return np.stack(X), np.array(y, dtype=int)

    # 2) train/test 로드
    X_tr_full, y_tr_full = _load_runs(
        os.path.join(root_dir, 'training'), train_map)   # :contentReference[oaicite:3]{index=3}
    X_te,     y_te       = _load_runs(
        os.path.join(root_dir, 'testing'),  test_map)   # :contentReference[oaicite:4]{index=4}

    # 3) 간이 SNR 계산 (전체 평균/배경 std)
    bg_mask = (y_tr_full == 0)
    if bg_mask.any():
        bg_std = X_tr_full[bg_mask].std(axis=0) + 1e-6
    else:
        bg_std = np.ones(X_tr_full.shape[1])
    snr_tr_full = X_tr_full.mean(axis=1) / bg_std.mean()
    snr_te      = X_te.mean(axis=1)       / bg_std.mean()

    # 4) train → train/val 분리
    X_tr, X_va, y_tr, y_va, snr_tr, snr_va = train_test_split(
        X_tr_full, y_tr_full, snr_tr_full,
        test_size=val_size,
        stratify=y_tr_full,
        random_state=random_seed
    )

    return X_tr, y_tr, snr_tr, X_va, y_va, snr_va, X_te, y_te, snr_te



def load_dataset(name: str, path: str, input_field: str):
    """
    Load dataset for given name and path.
    반환 형식:
      X_tr, y_tr, y_snr_tr,
      X_va, y_va, y_snr_va,
      X_te, y_te, y_snr_te
    """
    # # ─── dataset 분기 ───────────────────────────────────────────────────────
    # if name.lower() == "radai":
    #     return load_radai_dataset(path)
    # elif name.lower() == "topcoder":
    #     return load_topcoder_radiological_dataset(path)

    # ─── 기존 HDF5 로드 ───────────────────────────────────────────────────
    if os.path.isfile(path) and path.lower().endswith(('.h5', '.hdf5')):
        with h5py.File(path, 'r') as f:
            def get_arr(grp, key): return grp[key][:]
            train_grp, val_grp, test_grp = f['train'], f['val'], f['test']
            X_tr       = get_arr(train_grp, input_field)
            y_tr       = get_arr(train_grp, 'y_label')
            y_snr_tr   = get_arr(train_grp, 'y_snr')
            X_va       = get_arr(val_grp, input_field)
            y_va       = get_arr(val_grp, 'y_label')
            y_snr_va   = get_arr(val_grp, 'y_snr')
            X_te       = get_arr(test_grp, input_field)
            y_te       = get_arr(test_grp, 'y_label')
            y_snr_te   = get_arr(test_grp, 'y_snr')
        return X_tr, y_tr, y_snr_tr, X_va, y_va, y_snr_va, X_te, y_te, y_snr_te

    # ─── 기타 .npz 디렉터리/파일 처리 ─────────────────────────────────────
    if os.path.isdir(path):
        npz_path = os.path.join(path, 'data.npz')
    elif path.lower().endswith('.npz') and os.path.isfile(path):
        npz_path = path
    else:
        npz_path = None

    if npz_path and os.path.isfile(npz_path):
        data = np.load(npz_path)
        X, y  = data['X'], data['y']
        N     = len(X)
        i1, i2 = int(0.8 * N), int(0.9 * N)
        # snr 정보가 없으면 None
        return (X[:i1], y[:i1], None,
                X[i1:i2], y[i1:i2], None,
                X[i2:], y[i2:], None)

    raise FileNotFoundError(f"Dataset not found or unsupported path: {path}")


def save_results(filename: str, header: list, row: list):
    """
    Save CSV results to 'filename' with given header and row values.
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w') as f:
        f.write(','.join(header) + '\n')
        f.write(','.join(map(str, row)) + '\n')

def make_dataloaders(X_tr, y_tr, X_va, y_va, X_te, y_te, model_type, batch_size):
    """Normalize, reshape, and wrap into PyTorch DataLoaders."""
    # #) Normalize
    # m = np.max(np.abs(X_tr))
    # X_tr, X_va, X_te = X_tr/m, X_va/m, X_te/m
    
    # 1) Standardization (z‑score) — train statistics로 train/val/test 모두 스케일링
    mu  = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0,  keepdims=True) + 1e-6
    X_tr = (X_tr - mu) / std
    X_va = (X_va - mu) / std
    X_te = (X_te - mu) / std

    # 2) Reshape for model
    if model_type == 'mlp':
        X_tr = X_tr.reshape(len(X_tr), -1)
        X_va = X_va.reshape(len(X_va), -1)
        X_te = X_te.reshape(len(X_te), -1)
    else:
        X_tr = X_tr[:, None, :]
        X_va = X_va[:, None, :] 
        X_te = X_te[:, None, :]

    # 3) DataLoader factory
    def loader(X, y, shuffle):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                           torch.tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=min(4, os.cpu_count()), pin_memory=True,
                          persistent_workers=True, prefetch_factor=2)
    return loader(X_tr, y_tr, True), loader(X_va, y_va, False), loader(X_te, y_te, False)

# def build_model(model_type, seq_len, num_classes, device):
#     """
#     Instantiate and move to device the requested model.
#     Supports 'MLP', 'CNN', 'CNNdeep', and so forth.
#     """
    
#     cls_map = {
#         'MLP':          MLP,
#         'CNN':          CNN,
#         'CNNdeep':      CNNDeep,
#         'CaCNN':        CACNN,   # Channel‐Attention 기반 8-class CNN (Xi'an 연구진 모델)
#         'ConvAE':       ConvAutoencoder,
#         'CnnMlp':       UrbanRadiationCNNMLP256,
#         'ResNet1D50':   ResNet1D50
#     }
#     model = cls_map[model_type](seq_len, num_classes).to(device)
#     return model

# PATCH: utils.py build_model 교체
def build_model(model_type, seq_len, num_classes, device):
    # 입력 이름을 소문자로 표준화
    key = model_type.lower()
    # 통일된 생성 래퍼
    if key == 'mlp':
        model = MLP(input_dim=seq_len, num_classes=num_classes)
    elif key in ('cnn',):
        model = CNN(seq_len=seq_len, num_classes=num_classes)
    elif key in ('cnn_deep','cnndeep'):
        model = CNNDeep(seq_len=seq_len, num_classes=num_classes)
    elif key in ('ca_cnn','cacnn'):
        model = CACNN(seq_len=seq_len, num_classes=num_classes)
    elif key in ('convae','convautoencoder','autoencoder'):
        # 분류 헤드까지 갖는 구조이므로 num_classes 전달
        model = ConvAutoencoder(seq_len=seq_len, num_classes=num_classes)
    elif key in ('cnnmlp256','cnn_mlp','cnnmlp'):
        model = UrbanRadiationCNNMLP256(input_dim=seq_len, num_classes=num_classes)
    elif key in ('resnet1d50','resnet50_1d'):
        model = ResNet1D50(seq_len, num_classes)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    return model.to(device)
