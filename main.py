# File: main.py
# Author: IW Choi
# Created: 2025-06-26
# Description: Experiment pipeline with Dryad/.npz loading, preprocessing, PyTorch training & SNR split.

import os
import argparse

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from config import EPOCHS, BATCH_SIZE, LEARNING_RATE, DATASETS
from utils import (
    load_preprocessing_config,
    load_dataset,
    make_dataloaders,
    build_model,
    save_results
)
from preprocess import preprocess_data
from models import MLP, CNN, CNNDeep    
from trainer import train_and_validate, evaluate, evaluate_snr_split

def parse_args():
    p = argparse.ArgumentParser("Classification experiments")
    p.add_argument('--dataset',     choices=DATASETS.keys(), required=True)
    p.add_argument('--input_field', choices=['X','X_s'],      default='X')
    p.add_argument('--preprocess',  choices=load_preprocessing_config().keys(), required=True)
    p.add_argument('--snr_split',   choices=['none','median'], default='none')
    p.add_argument('--model',
        choices=['mlp','cnn','cnn_deep','ca_cnn'],
        required=True)
    p.add_argument('--subset_classes',
        type=str, default=None,
        help='Comma-separated subset class indices, e.g. "0,2,4,5,7,8,10,12"')
    # hyperparams override
    p.add_argument('--epochs',     type=int,   default=EPOCHS)
    p.add_argument('--batch_size', type=int,   default=BATCH_SIZE)
    p.add_argument('--lr',         type=float, default=LEARNING_RATE)
    p.add_argument('--device',     type=str,   default='auto',
        help="Device to use: 'auto' (default), 'cpu', 'cuda' or 'cuda:0' etc.")
    p.add_argument('--snr_threshold', type=float, default=None,
        help="Exclude all training/validation/test samples with y_snr < threshold")
    return p.parse_args()

def main():
    args = parse_args()
    pp_cfg = load_preprocessing_config()
    data_path = DATASETS[args.dataset]

    # 1) Load raw data
    X_tr, y_tr, y_snr_tr, X_va, y_va, y_snr_va, X_te, y_te, y_snr_te = load_dataset(
        args.dataset, data_path, args.input_field
    )
    y_snr = y_snr_te


    # 2) Preprocess
    X_tr, X_va, X_te = preprocess_data(
        X_tr, X_va, X_te, args.preprocess, pp_cfg
    )

    # --- SNR 필터링 ---
    snr_threshold = getattr(args, 'snr_threshold', None)
    if snr_threshold is not None:
        from utils import filter_by_snr
        X_tr, y_tr = filter_by_snr(X_tr, y_tr, y_snr_tr, snr_threshold)
        X_va, y_va = filter_by_snr(X_va, y_va, y_snr_va, snr_threshold)
        X_te, y_te = filter_by_snr(X_te, y_te, y_snr, snr_threshold)
        print(f"SNR filtering: threshold={snr_threshold}")

    # --- 서브셋 클래스 필터링 ---
    if args.subset_classes:
        from utils import filter_by_classes
        classes = [int(x) for x in args.subset_classes.split(',')]
        X_tr, y_tr = filter_by_classes(X_tr, y_tr, classes)
        X_va, y_va = filter_by_classes(X_va, y_va, classes)
        X_te, y_te = filter_by_classes(X_te, y_te, classes)
        print(f"Using subset classes: {classes} → labels remapped 0~{len(classes)-1}")

    # 3) Prepare DataLoaders
    train_loader, val_loader, test_loader = make_dataloaders(
        X_tr, y_tr, X_va, y_va, X_te, y_te,
        args.model, args.batch_size
    )

    # 4) Build model, optimizer, loss
    # device selection: allow overriding with --device, otherwise auto-detect
    if args.device.lower() != 'auto':
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # print device info for debugging/performance
    try:
        print(f"Using device: {device}")
        if device.type == 'cuda':
            cuda_count = torch.cuda.device_count()
            try:
                name = torch.cuda.get_device_name(torch.cuda.current_device())
            except Exception:
                name = '<unknown>'
            print(f"CUDA available: {torch.cuda.is_available()}, count={cuda_count}, name={name}")
            # enable cuDNN autotuner for potential speedups on fixed-size inputs
            torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    seq_len   = X_tr.shape[-1]
    num_classes = len(np.unique(y_tr))
    model     = build_model(args.model, seq_len, num_classes, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    # 5) Train & validate
    tr_loss, tr_acc, vl_loss, vl_acc = train_and_validate(
        model, train_loader, val_loader,
        criterion, optimizer, device, args.epochs
    )

    # 6) Final test evaluation
    ts_loss, ts_acc = evaluate(model, test_loader, criterion, device)

    # make test accuracy easy to parse by external sweep runners
    try:
        print(f"test_acc={ts_acc:.6f}")
    except Exception:
        pass

    # #
    # from sklearn.metrics import confusion_matrix
    # y_pred = model.predict(X_te)
    # y_pred_class = np.argmax(y_pred, axis=1)
    # cm = confusion_matrix(y_te, y_pred)
    # print(cm)


    # 7) Optional SNR-split evaluation
    snr_results = {}
    if args.snr_split == 'median' and y_snr is not None:
        snr_results = evaluate_snr_split(
            model, X_te, y_te, y_snr,
            criterion, device, args.batch_size
        )

    # 8) Save results to CSV
    header = ["epoch","train_loss","train_acc","val_loss","val_acc","test_loss","test_acc"]
    row    = [args.epochs, tr_loss, tr_acc, vl_loss, vl_acc, ts_loss, ts_acc]
    if snr_results:
        header += ["low_loss","low_acc","high_loss","high_acc"]
        row    += [*snr_results['low'], *snr_results['high']]

    out_csv = f"results/{args.dataset}_{args.model}_{args.preprocess}_snr-{args.snr_split}.csv"
    save_results(out_csv, header, row)

if __name__ == '__main__':
    main()
