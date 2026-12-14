"""Paper Table 1 baselines: DeepGini (+ MaxP, Margin) and DSA, each thresholded with an RF."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

# step_unc columns: entropy, chosen-token prob, p_top1, p_top2, gini


def uncertainty_scores(step_unc):
    return {"DeepGini": float(step_unc[:, 4].mean()), "MaxP": float(1 - step_unc[:, 2].mean()),
            "Margin": float(-(step_unc[:, 2] - step_unc[:, 3]).mean())}


def dsa(train, train_cls, test, test_cls):
    """Distance-based Surprise Adequacy; without >= 2 classes: distance to the nearest training trace (DSA*)."""
    classes = {c for c in train_cls if c is not None}
    tcls = np.array(train_cls, dtype=object)
    out = np.empty(len(test))
    for i, (x, c) in enumerate(zip(test, test_cls)):
        d = np.linalg.norm(train - x, axis=1)
        same = tcls == c
        if len(classes) < 2 or c is None or not same.any() or same.all():
            out[i] = d.min()
            continue
        j = np.where(same)[0][np.argmin(d[same])]
        out[i] = d[j] / max(np.linalg.norm(train[~same] - train[j], axis=1).min(), 1e-12)
    return out


def rf_threshold(train_score, y_train, test_score, seed):
    rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=seed)
    rf.fit(np.reshape(train_score, (-1, 1)), y_train)
    return rf.predict_proba(np.reshape(test_score, (-1, 1)))[:, 1]
