def confusion_matrix_values(actual, predicted):
    TP = TN = FP = FN = 0

    for a, p in zip(actual, predicted):
        if a == 1 and p == 1:
            TP += 1
        elif a == 0 and p == 0:
            TN += 1
        elif a == 0 and p == 1:
            FP += 1
        elif a == 1 and p == 0:
            FN += 1

    return TP, TN, FP, FN


def accuracy(TP, TN, FP, FN):
    return (TP + TN) / (TP + TN + FP + FN)


def precision(TP, FP):
    return TP / (TP + FP) if (TP + FP) != 0 else 0


def recall(TP, FN):
    return TP / (TP + FN) if (TP + FN) != 0 else 0


def f1_score(p, r):
    return 2 * (p * r) / (p + r) if (p + r) != 0 else 0