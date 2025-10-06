# visualization.py
# Author: IW Choi
# Created: 2025-07-01
# Description: Training history plotting and confusion matrix utilities.

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


def abc_fn():
    return 0


def plot_confusion_matrix(model, test_loader, device,
                          class_names=None,
                          figsize=(8, 6),
                          save_path=None,
                          zero_division=0):
    """
    Compute and plot the confusion matrix (plus print classification report)
    for the given model and test_loader.

    Args:
        model (torch.nn.Module): trained model
        test_loader (DataLoader): DataLoader for test set
        device (torch.device): cpu or cuda device
        class_names (list of str or None): labels for each class; if None, defaults to ['0','1',...]
        figsize (tuple): size of the heatmap figure
        save_path (str or None): if provided, save the heatmap under this path prefix
        zero_division (int): zero_division parameter for classification_report
    """
    # 1) 평가 모드로 전환
    model.eval()

    # 2) 예측 및 레이블 수집
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            logits = model(X_batch)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(y_batch.numpy())

    # 3) 1D 배열로 결합
    y_true = np.concatenate(all_labels, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)

    # 4) Confusion Matrix 및 Classification Report
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred,
        target_names=class_names if class_names else None,
        zero_division=zero_division
    )
    print("Classification Report:\n", report)
    if save_path:
        rpt_path = f"{save_path}_report.txt"
        with open(rpt_path, 'w') as f:
            f.write("Classification Report:\n")
            f.write(report)
        # print(f"Classification report saved to {rpt_path}")

    # 5) 클래스 이름 설정
    n_classes = cm.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(n_classes)]

    # 6) 히트맵 그리기
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}_confusion.png", bbox_inches='tight')
    plt.show()

    return cm, report

def plot_training_history(history, figsize=(12, 5), save_path=None):
    """
    Plot train/validation loss and accuracy curves.

    Args:
        history (dict): {
            'train_loss': [..],
            'val_loss':   [..],
            'train_acc':  [..],
            'val_acc':    [..]
        }
        figsize (tuple): matplotlib figure size
        save_path (str or None): if provided, save the figures under this prefix
    """
    epochs = range(1, len(history['train_loss']) + 1)

    # 손실 곡선
    plt.figure(figsize=figsize)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'],   label='Val Loss')
    plt.title('Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    if save_path:
        plt.savefig(f"{save_path}_loss.png", bbox_inches='tight')
    plt.show()

    # 정확도 곡선
    plt.figure(figsize=figsize)
    plt.plot(epochs, history['train_acc'], label='Train Acc')
    plt.plot(epochs, history['val_acc'],   label='Val Acc')
    plt.title('Accuracy per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    if save_path:
        plt.savefig(f"{save_path}_acc.png", bbox_inches='tight')
    plt.show()

