# -*- coding: utf-8 -*-
"""
Module: MODWT Signal Processing Toolkit for Nuclear Spectra

Description:
    Implementations of Maximal Overlap Discrete Wavelet Transform (MODWT) and
    Multiresolution Analysis (MRA) functions, along with noise-filtering utility.

Functions:
    - upArrow_op:         Upsample filter coefficients for level-wise expansion
    - period_list:        Periodize or pad filter/kernel to match signal length
    - circular_convolve_mra:
                           FFT-based circular convolution for MRA components
    - circular_convolve_d: Detail/smooth convolution for one decomposition level
    - circular_convolve_s: Synthesis convolution for one reconstruction level
    - modwt:              Perform multi-level MODWT decomposition
    - imodwt:             Inverse MODWT reconstruction
    - modwtmra:           Perform MODWT-based Multiresolution Analysis
    - noisefiltering:     Denoise signals by selective inverse reconstruction

History:
    2024-05-28  서동휘         Initial version: MODWT 를 위한 모든 모듈 이곳에 정리.
    2025-05-02  IW Choi       Added detailed docstrings and restructured code
"""

import numpy as np
import pywt


# -- Helper Functions ---------------------------------------------------------

def upArrow_op(li, j):
    """
    Upsample filter/list `li` by inserting zeros between coefficients.

    Parameters:
        li (list or array): 1D filter coefficients
        j (int): Upsampling level (0 returns [1])

    Returns:
        np.ndarray: Upsampled coefficient array
    """
    if j == 0:
        return np.array([1])
    N = len(li)
    length = 2**(j - 1) * (N - 1) + 1
    upsampled = np.zeros(length)
    for i, coeff in enumerate(li):
        upsampled[2**(j - 1) * i] = coeff
    return upsampled


def period_list(li, N):
    """
    Pad or periodize list `li` to length multiple of N, then fold blocks.

    Parameters:
        li (list or array): 1D input array or filter
        N (int): Target length

    Returns:
        np.ndarray: Periodized/padded array of length N
    """
    arr = list(li)
    pad_len = (N - len(arr) % N) % N
    arr += [0] * pad_len
    if len(arr) < 2 * N:
        return np.array(arr)
    # fold by summing each block of length N
    blocks = np.reshape(arr, (-1, N))
    return np.sum(blocks, axis=0)


def circular_convolve_mra(signal, ker):
    """
    Perform circular convolution via FFT (used in MRA reconstruction).

    Parameters:
        signal (1D array): Input signal
        ker (1D array):  Kernel of same length

    Returns:
        list: Convolved output (int32 values)
    """
    # FFT-based multiplication and inverse transform
    sig_fft = np.fft.fft(signal)
    ker_fft = np.fft.fft(np.flip(ker))
    convolved = np.real(np.fft.ifft(sig_fft * ker_fft))
    return np.flip(convolved).astype(np.int32).tolist()


def circular_convolve_d(h_t, v_prev, j):
    """
    Convolution for decomposition at level j (detail or smooth).

    Parameters:
        h_t (1D array): Filter (scaled high- or low-pass)
        v_prev (1D array): Coefficients from previous level
        j (int): Decomposition level (1-based)

    Returns:
        np.ndarray: v_j (smooth) or w_j (detail) coefficients
    """
    N = len(v_prev)
    L = len(h_t)
    w_j = np.zeros(N)
    idx = np.arange(L)
    for t in range(N):
        # circular shifts by 2^(j-1)
        positions = (t - 2**(j - 1) * idx) % N
        w_j[t] = np.dot(h_t, v_prev[positions])
    return w_j


def circular_convolve_s(h_t, g_t, w_j, v_j, j):
    """
    Synthesis convolution for reconstruction at level j.

    Parameters:
        h_t (1D array): High-pass filter
        g_t (1D array): Low-pass filter
        w_j (1D array): Detail coefficients at level j
        v_j (1D array): Smooth coefficients at level j
        j (int): Level index

    Returns:
        np.ndarray: v_{j-1} reconstructed coefficients
    """
    N = len(v_j)
    L = len(h_t)
    v_prev = np.zeros(N)
    idx = np.arange(L)
    for t in range(N):
        pos = (t + 2**(j - 1) * idx) % N
        v_prev[t] = np.dot(h_t, w_j[pos]) + np.dot(g_t, v_j[pos])
    return v_prev


# -- Core MODWT Functions ---------------------------------------------------

def modwt(x, filters, level):
    """
    Maximal Overlap Discrete Wavelet Transform decomposition.

    Parameters:
        x (1D array): Input signal
        filters (str): Wavelet name (e.g., 'haar', 'db2')
        level (int): Number of decomposition levels

    Returns:
        np.ndarray: Coefficient matrix of shape (level+1, len(x))
    """
    wave = pywt.Wavelet(filters)
    h_t = np.array(wave.dec_hi) / np.sqrt(2)
    g_t = np.array(wave.dec_lo) / np.sqrt(2)
    v = x.copy()
    coeffs = []
    for j in range(1, level + 1):
        w = circular_convolve_d(h_t, v, j)
        v = circular_convolve_d(g_t, v, j)
        coeffs.append(w)
    coeffs.append(v)
    return np.vstack(coeffs)


def imodwt(w, filters):
    """
    Inverse MODWT reconstruction from coefficient matrix.

    Parameters:
        w (2D array): MODWT coefficients (detail + final smooth)
        filters (str): Wavelet name

    Returns:
        np.ndarray: Reconstructed signal of length w.shape[1]
    """
    wave = pywt.Wavelet(filters)
    h_t = np.array(wave.dec_hi) / np.sqrt(2)
    g_t = np.array(wave.dec_lo) / np.sqrt(2)
    level = w.shape[0] - 1
    v = w[-1]
    for j in reversed(range(level)):
        v = circular_convolve_s(h_t, g_t, w[j], v, j+1)
    return v


def modwtmra(w, filters):
    """
    Multiresolution analysis: reconstruct detail & smooth components.

    Parameters:
        w (2D array): MODWT coefficients
        filters (str): Wavelet name

    Returns:
        np.ndarray: Matrix of MRA components (detail levels + smooth)
    """
    wave = pywt.Wavelet(filters)
    h = wave.dec_hi
    g = wave.dec_lo
    coeffs_count, N = w.shape
    level = coeffs_count - 1

    # accumulate low-pass for synthesis
    g_accum = [1]
    D_components = []
    for j in range(level):
        g_accum = np.convolve(g_accum, upArrow_op(g, j))
        h_up = np.convolve(g_accum, upArrow_op(h, j+1)) / (2**((j+1)/2))
        if j == 0:
            h_up = np.array(h)/np.sqrt(2)
        h_up = period_list(h_up, N)
        D_components.append(circular_convolve_mra(h_up, w[j]))

    # final smooth component
    g_accum = np.convolve(g_accum, upArrow_op(g, level))
    g_up = period_list(g_accum/(2**(level/2)), N)
    S = circular_convolve_mra(g_up, w[-1])
    D_components.append(S)

    return np.vstack(D_components)


def noisefiltering(data, outlayer, shift):
    """
    Denoise multi-signal array by removing highest-detail layers.

    Parameters:
        data (2D array): Each row is a 1D signal
        outlayer (int): Number of highest detail layers to remove
        shift (int): Circular shift for phase correction

    Returns:
        np.ndarray: Denoised signals (same shape as input)
    """
    max_level = 6
    wavelet = 'haar'
    output = np.zeros_like(data)
    for idx, sig in enumerate(data):
        coeffs = modwt(sig, wavelet, max_level)
        # keep only lower levels for reconstruction
        rec = imodwt(coeffs[max_level-outlayer:max_level+1, :], wavelet)
        rec = np.roll(rec, shift)
        rec = rec/np.max(rec)
        rec[rec < 0] = 0
        output[idx] = rec
    return output
