
from ml_utils import encode_labels, split_and_scale, apply_threshold
from ml_utils import confusion_counts, precision_recall, f1
import numpy as np


def test_encode_labels():
    assert encode_labels(["Yes", " no ", "YES"]) == [1, 0, 1]


def test_split_and_scale():
    X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)
    assert len(X_train) == 6
    assert len(X_test) == 2
    assert np.allclose(scaler.mean_, [4.33333333])


def test_apply_threshold():
    assert apply_threshold([0.2, 0.5, 0.8]) == [0, 1, 1]


def test_confusion_counts():
    assert confusion_counts([0, 0, 1, 1], [0, 1, 0, 1]) == (1, 1, 1, 1)


def test_precision_recall():
    assert precision_recall([0, 0, 1, 1], [0, 1, 0, 1]) == (0.5, 0.5)


def test_precision_recall_zero():
    assert precision_recall([0, 0], [0, 0]) == (0.0, 0.0)


def test_f1():
    assert f1(0.8, 0.6) == 0.686


def test_f1_zero():
    assert f1(0.0, 0.0) == 0.0

def test_encode_labels_lowercase():
    assert encode_labels(["yes", "no"]) == [1, 0]

def test_encode_labels_spaces():
    assert encode_labels([" Yes ", " NO "]) == [1, 0]

def test_threshold_custom():
    assert apply_threshold([0.3, 0.6, 0.9], 0.6) == [0, 1, 1]

def test_confusion_counts_all_correct():
    assert confusion_counts([0, 1, 0, 1], [0, 1, 0, 1]) == (2, 0, 0, 2)

def test_confusion_counts_all_wrong():
    assert confusion_counts([0, 1, 0, 1], [1, 0, 1, 0]) == (0, 2, 2, 0)

def test_precision_recall_perfect():
    assert precision_recall([0, 1, 0, 1], [0, 1, 0, 1]) == (1.0, 1.0)

def test_f1_perfect():
    assert f1(1.0, 1.0) == 1.0
