'''
Concrete Evaluate class for the binary sentiment classification of Stage 4-3.

Precision, recall and F1 are reported for the positive class (index 1) together with the
macro average over the two classes.  The IMDb testing set is exactly balanced (12,500 reviews
per class), so macro recall equals accuracy and weighted averages equal macro averages; only
the metrics that carry information are computed.  Macro F1 is the number that exposes a model
that collapses to one class (1/3 for either collapse), and `predicted_positive_rate` shows
which way a biased model leans.

Changes with respect to the first version:

  * the inputs are validated (same length, only the labels 0 and 1, no silent float truncation),
  * the confusion matrix is a nested list (JSON safe) and is printed,
  * a 95% interval for the accuracy (normal approximation, sampling noise of the test set only,
    not seed noise),
  * `mcnemar` compares two models on the same test reviews (exact two sided test),
  * `accuracy_by_rating` reports the accuracy for every star rating.
'''

import math

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

from local_code.base_class.evaluate import evaluate


def _as_labels(values, name):
    array = np.asarray(values).ravel()
    if array.dtype.kind == 'f':
        if not np.all(np.equal(np.mod(array, 1), 0)):
            raise ValueError(name + ' must hold class labels, not probabilities')
    array = array.astype(np.int64)
    if array.size and not set(np.unique(array)).issubset({0, 1}):
        raise ValueError(name + ' may only contain the labels 0 and 1')
    return array


class Evaluate_Metrics(evaluate):
    data = None
    label_names = ['negative', 'positive']

    def _labels(self):
        true_y = _as_labels(self.data['true_y'], 'true_y')
        pred_y = _as_labels(self.data['pred_y'], 'pred_y')
        if len(true_y) != len(pred_y):
            raise ValueError('true_y and pred_y have different lengths')
        return true_y, pred_y

    def evaluate(self):
        print('evaluating performance...')
        true_y, pred_y = self._labels()
        labels = [0, 1]
        accuracy = float(accuracy_score(true_y, pred_y))
        standard_error = math.sqrt(accuracy * (1 - accuracy) / max(len(true_y), 1))
        return {
            'accuracy': accuracy,
            'accuracy_ci95': [max(0.0, accuracy - 1.96 * standard_error),
                              min(1.0, accuracy + 1.96 * standard_error)],
            'precision': float(precision_score(true_y, pred_y, labels=labels, pos_label=1,
                                               average='binary', zero_division=0)),
            'recall': float(recall_score(true_y, pred_y, labels=labels, pos_label=1,
                                         average='binary', zero_division=0)),
            'f1': float(f1_score(true_y, pred_y, labels=labels, pos_label=1,
                                 average='binary', zero_division=0)),
            'f1_negative': float(f1_score(true_y, pred_y, labels=labels, pos_label=0,
                                          average='binary', zero_division=0)),
            'f1_macro': float(f1_score(true_y, pred_y, labels=labels, average='macro',
                                       zero_division=0)),
            'precision_macro': float(precision_score(true_y, pred_y, labels=labels,
                                                     average='macro', zero_division=0)),
            'recall_macro': float(recall_score(true_y, pred_y, labels=labels, average='macro',
                                               zero_division=0)),
            'predicted_positive_rate': float(np.mean(pred_y == 1)) if len(pred_y) else 0.0,
            'confusion_matrix': confusion_matrix(true_y, pred_y, labels=labels).tolist(),
            'n': int(len(true_y)),
        }

    @staticmethod
    def accuracy_by_rating(true_y, pred_y, ratings):
        '''{star rating: (accuracy, number of reviews)}'''
        true_y, pred_y = _as_labels(true_y, 'true_y'), _as_labels(pred_y, 'pred_y')
        ratings = np.asarray(ratings).ravel()
        result = {}
        for rating in sorted(set(int(value) for value in ratings)):
            mask = ratings == rating
            result[rating] = (float(np.mean(true_y[mask] == pred_y[mask])), int(mask.sum()))
        return result

    @staticmethod
    def mcnemar(true_y, pred_a, pred_b):
        '''
        Exact two sided McNemar test on paired predictions.
        Returns (only A correct, only B correct, p value).
        '''
        true_y = _as_labels(true_y, 'true_y')
        correct_a = _as_labels(pred_a, 'pred_a') == true_y
        correct_b = _as_labels(pred_b, 'pred_b') == true_y
        only_a = int(np.sum(correct_a & ~correct_b))
        only_b = int(np.sum(~correct_a & correct_b))
        n = only_a + only_b
        if n == 0:
            return only_a, only_b, 1.0
        tail = sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1))
        return only_a, only_b, float(min(1.0, 2.0 * tail / 2 ** n))

    def print_metrics(self, metrics, title='evaluation result'):
        print('************ ' + str(title) + ' ************')
        print('accuracy            : ' + str(round(100 * metrics['accuracy'], 2))
              + ' %  (95% interval '
              + str(round(100 * metrics['accuracy_ci95'][0], 2)) + ' to '
              + str(round(100 * metrics['accuracy_ci95'][1], 2)) + ')')
        for key, label in [('precision', 'precision (positive)'), ('recall', 'recall    (positive)'),
                           ('f1', 'f1        (positive)'), ('f1_macro', 'f1        (macro)   ')]:
            print(label.ljust(20) + ': ' + str(round(100 * metrics[key], 2)))
        print('predicted positive  : ' + str(round(100 * metrics['predicted_positive_rate'], 1)) + ' %')
        matrix = metrics['confusion_matrix']
        print('confusion matrix (rows: true negative / positive, columns: predicted):')
        print('  ' + str(matrix[0]))
        print('  ' + str(matrix[1]))

    def print_report(self, title='per class report'):
        print('************ ' + str(title) + ' ************')
        true_y, pred_y = self._labels()
        print(classification_report(true_y, pred_y, labels=[0, 1],
                                    target_names=self.label_names, zero_division=0))