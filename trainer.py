# -- trainer.py --
"""Training and evaluation utilities."""

import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

def standardize_1d_input(X):
    # if isinstance(X, (list, tuple)):
    #     X = X[0]
    # elif isinstance(X, dict):
    #     for v in X.values():
    #         if torch.is_tensor(v) or isinstance(v, np.ndarray):
    #             X = v; break
    # if not torch.is_tensor(X):
    #     X = torch.as_tensor(X)

    # # (B,L) -> (B,1,L)
    # if X.ndim == 2:
    #     X = X.unsqueeze(1)
    # elif X.ndim == 3:
    #     # (B,L,C) -> (B,C,L) 만 처리 (채널이 뒤에 있으면 바꿈)
    #     if X.shape[1] > X.shape[2]:
    #         X = X.permute(0, 2, 1)
    # else:
    #     raise ValueError(f"Expect 2D/3D tensor, got {tuple(X.shape)}")
    # return X.contiguous()
    return X


def train_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch."""
    model.train()
    total_loss = total_correct = total = 0
    for X, y in loader:
        # X, y = X.to(device), y.to(device)
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()

        # gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item() * X.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total += X.size(0)

    return total_loss / total, total_correct / total

def eval_epoch(model, loader, criterion, device):
    """Run one evaluation epoch."""
    model.eval()
    total_loss = total_correct = total = 0
    with torch.no_grad():
        for X, y in loader:
            # X, y = X.to(device), y.to(device)
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(X)
            loss = criterion(logits, y)
            total_loss += loss.item() * X.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total += X.size(0)

    return total_loss / total, total_correct / total

def train_and_validate(model, train_loader, val_loader,
                       criterion, optimizer, device,
                       epochs, scheduler=None, writer=None):
    """
    Train and validate for `epochs` epochs.
    Returns:
      history: dict with lists for train_loss, train_acc, val_loss, val_acc
    """
    if writer is None:
        class _Null: 
            def add_scalar(*args, **kwargs): pass
            def add_histogram(*args, **kwargs): pass
        writer = _Null()
    

    print(">>> criterion is:", type(criterion))

    best_val_loss = float('inf')
    no_improve    = 0

    history = {
        'train_loss': [],
        'train_acc':  [],
        'val_loss':   [],
        'val_acc':    []
    }

    for ep in range(1, epochs + 1):
        # --- Train & Eval
        tr_loss, tr_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        vl_loss, vl_acc = eval_epoch(
            model, val_loader,   criterion, device
        )
        
        # lr 스케줄링
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(vl_loss)
            else:
                scheduler.step()

        # --- EarlyStopping ---
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            no_improve    = 0
            # (선택) 모델 체크포인트 저장
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            no_improve += 1

        if no_improve >= 20:
            print(f"EarlyStopping: {no_improve} epochs with no improvement.")
            break

        # 로그 출력
        print(f"[{ep:02d}/{epochs:02d}] "
              f"train_loss={tr_loss:.4f}, train_acc={tr_acc:.2f}  "
              f"val_loss={vl_loss:.4f}, val_acc={vl_acc:.2f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        # 히스토리 기록
        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(vl_loss)
        history['val_acc'].append(vl_acc)

        # epoch-level logging
        writer.add_scalar('Loss/train', tr_loss, ep)
        writer.add_scalar('Accuracy/train', tr_acc, ep)
        writer.add_scalar('Loss/val', vl_loss, ep)
        writer.add_scalar('Accuracy/val', vl_acc, ep)

        # gradient 히스토그램
        for name, param in model.named_parameters():
            if param.grad is not None:
                writer.add_histogram(f'{name}.grad', param.grad, ep)

    return history

def evaluate(model, test_loader, criterion, device):
    """Evaluate on test_loader and print metrics."""
    loss, acc = eval_epoch(model, test_loader, criterion, device)
    print(f"Test(all): loss={loss:.4f}, acc={acc:.2f}")
    return loss, acc

def evaluate_snr_split(model, X_te, y_te, snr_te, criterion, device, batch_size):
    """
    Perform median-based SNR split evaluation.
    Returns dict: {'low': (loss, acc), 'high': (loss, acc)}.
    """
    median = np.median(snr_te)
    results = {}
    for label, mask in [('low', snr_te < median), ('high', snr_te >= median)]:
        ds = TensorDataset(
            torch.tensor(X_te[mask], dtype=torch.float32),
            torch.tensor(y_te[mask], dtype=torch.long)
        )
        loader = DataLoader(ds, batch_size=batch_size)
        loss, acc = eval_epoch(model, loader, criterion, device)
        print(f"Test({label} SNR): loss={loss:.4f}, acc={acc:.2f}")
        results[label] = (loss, acc)
    return results
