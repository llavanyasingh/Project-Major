# utils.py
import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import matplotlib.pyplot as plt
import itertools
import pandas as pd
import time

def draw_bboxes(frame, boxes, labels, distances=None):
    """
    boxes: Nx4 xyxy
    labels: list of class names
    distances: list of meters or None
    """
    out = frame.copy()
    for i, b in enumerate(boxes):
        x1,y1,x2,y2 = map(int, b)
        label = labels[i]
        dist = distances[i] if distances is not None else None
        text = f"{label}"
        if dist is not None:
            text += f" {dist:.2f}m"
        # color
        color = (0,255,0)
        cv2.rectangle(out, (x1,y1), (x2,y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(out, (x1, y1 - int(1.2*th) - 6), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, text, (x1+3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1, cv2.LINE_AA)
    return out

def navigation_hint(box_center_x, frame_width):
    """
    Returns 'left', 'right', 'center' relative hint based on normalized center_x
    """
    cx_norm = box_center_x / frame_width
    if cx_norm < 0.4:
        return "left"
    elif cx_norm > 0.6:
        return "right"
    else:
        return "center"

def plot_confusion_matrix(y_true, y_pred, class_names, title='Confusion matrix', save_path=None):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    fig, ax = plt.subplots(figsize=(6,6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names, yticklabels=class_names,
           ylabel='True label',
           xlabel='Predicted label',
           title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig

def compute_metrics(y_true, y_pred, class_names):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(len(class_names)), zero_division=0)
    metrics = {}
    for idx, name in enumerate(class_names):
        metrics[name] = {'precision': float(precision[idx]), 'recall': float(recall[idx]), 'f1': float(f1[idx])}
    return metrics
