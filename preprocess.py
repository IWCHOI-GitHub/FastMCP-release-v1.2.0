# preprocess.py
import numpy as np
from modwt_pkg_v2 import noisefiltering

def preprocess_data(X_tr, X_va, X_te, method, cfg):
    if method == 'raw':
        return X_tr, X_va, X_te
    elif method == 'modwt':
        # 예시: 최상위 디테일 1계층 제거 + 시프트 0
        X_tr_f = noisefiltering(X_tr, outlayer=1, shift=0)
        X_va_f = noisefiltering(X_va, outlayer=1, shift=0)
        X_te_f = noisefiltering(X_te, outlayer=1, shift=0)
        return X_tr_f, X_va_f, X_te_f
    else:
        # 기본: 변화 없음
        return X_tr, X_va, X_te
