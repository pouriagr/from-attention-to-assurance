"""Zones, BCC/NCC/ECC and the online error predictor (paper Sec. 3.2-3.3), following the
paper's equations (the released package's NCC/ECC formulas and class labels differ)."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

CANDIDATES = ["rf", "svm", "lr", "hgb"]


def make_predictor(name: str, seed: int = 0):
    """rf / svm = the paper's settings; lr / hgb = class-balanced additions."""
    clip = FunctionTransformer(lambda z: np.clip(z, -10, 10))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
    if name == "svm":
        return SVC(kernel="rbf", probability=True, random_state=seed)
    if name == "lr":
        return make_pipeline(clip, StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000))
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              l2_regularization=1.0, class_weight="balanced", random_state=seed)
    raise ValueError(name)


def cv_select(Z, y, seed=0, names=CANDIDATES, folds=5):
    """Pick the predictor with the best cross-validated AUROC on the training data only."""
    y = np.asarray(y).astype(int)
    k = int(min(folds, np.bincount(y).min()))
    if k < 2:
        return "rf", {}, make_predictor("rf", seed).fit(Z, y)
    cv = StratifiedKFold(k, shuffle=True, random_state=seed)
    scores = {n: float(roc_auc_score(y, cross_val_predict(make_predictor(n, seed), Z, y, cv=cv,
                                                          method="predict_proba")[:, 1])) for n in names}
    best = max(scores, key=scores.get)
    return best, scores, make_predictor(best, seed).fit(Z, y)


def elbow_k(Z: np.ndarray, grid: list[int], seed: int) -> tuple[int, dict]:
    """Paper: minimise WSS/BSS and pick the elbow of that curve (max distance to the chord)."""
    grid = [k for k in grid if 2 <= k <= max(2, len(Z) // 5)]
    grand = Z.mean(0)
    ratios = {}
    for k in grid:
        km = KMeans(k, n_init=4, random_state=seed).fit(Z)
        wss = km.inertia_
        counts = np.bincount(km.labels_, minlength=k)
        bss = float((counts * ((km.cluster_centers_ - grand) ** 2).sum(1)).sum())
        ratios[k] = wss / max(bss, 1e-12)
    if len(grid) <= 2:
        return grid[-1], ratios
    x = np.array(grid, float)
    y = np.array([ratios[k] for k in grid])
    xn = (x - x[0]) / (x[-1] - x[0])
    yn = (y - y.min()) / max(y.max() - y.min(), 1e-12)
    chord = yn[0] + (yn[-1] - yn[0]) * xn
    return int(x[np.argmax(chord - yn)]), ratios


class AttentionAssurance:
    def __init__(self, acfg: dict, seed: int = 0):
        self.cfg = acfg
        self.seed = seed

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, wrong: np.ndarray, classes: list | None = None):
        X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        wrong = np.asarray(wrong).astype(int)
        classes = list(classes) if classes is not None else [None] * len(X)

        # 1. information-gain feature selection (RF with entropy criterion)
        if len(np.unique(wrong)) > 1:
            rf = RandomForestClassifier(n_estimators=300, criterion="entropy", n_jobs=-1,
                                        random_state=self.seed).fit(X, wrong)
            imp = rf.feature_importances_
        else:
            imp = np.ones(X.shape[1]) / X.shape[1]
        self.importances = imp
        if self.cfg.get("feature_selection") == "threshold":
            keep = np.where(imp > self.cfg["importance_threshold"])[0]
        else:
            order = np.argsort(-imp)
            n = int(np.searchsorted(np.cumsum(imp[order]), self.cfg["importance_mass"])) + 1
            keep = np.sort(order[:n])
        self.selected = keep

        # 2. robust (median / IQR) scaling, dropping constant features
        Xs = X[:, keep]
        q1, q3 = np.quantile(Xs, 0.25, 0), np.quantile(Xs, 0.75, 0)
        iqr = q3 - q1
        self.keep2 = iqr != 0
        self.median, self.iqr = np.median(Xs, 0), np.where(iqr == 0, 1.0, iqr)
        Z = self._scale(Xs)

        # 3. zones = k-means clusters with radius = farthest training member
        k = self.cfg["n_zones"]
        self.elbow_curve = None
        if k == "elbow":
            k, self.elbow_curve = elbow_k(Z, self.cfg["elbow_k_grid"], self.seed)
        k = int(min(k, len(Z)))
        self.km = KMeans(k, n_init=10, random_state=self.seed).fit(Z)
        self.k = k
        d = np.linalg.norm(Z - self.km.cluster_centers_[self.km.labels_], axis=1)
        rq = self.cfg.get("radius_quantile")      # None = paper's radius (farthest member); e.g. 0.95 = 95th percentile
        self.radius = np.array([(np.quantile(d[self.km.labels_ == i], rq) if rq else d[self.km.labels_ == i].max())
                                if (self.km.labels_ == i).any() else 0.0 for i in range(k)])

        # 4. classes seen in each zone during training
        self.all_classes = sorted({c for c in classes}, key=str)
        self.train_cls = [set() for _ in range(k)]
        for z, c in zip(self.km.labels_, classes):
            self.train_cls[z].add(c)

        # 5. online error predictors on the same behaviour space
        self.predictors = {}
        if len(np.unique(wrong)) > 1:
            for name in self.cfg.get("predictors", ["rf", "svm"]):
                if name == "cv":
                    self.cv_choice, self.cv_scores, self.predictors["cv"] = cv_select(Z, wrong, self.seed)
                else:
                    self.predictors[name] = make_predictor(name, self.seed).fit(Z, wrong)
        self.n_dims = Z.shape[1]
        return self

    def _scale(self, Xs):
        Z = ((Xs - self.median) / self.iqr)[:, self.keep2]
        clip = self.cfg.get("clip")             # paper Sec. 3.2: clip the robust z-scores so that a nearly constant
        return np.clip(Z, -clip, clip) if clip else Z   # feature (tiny IQR) cannot dominate the distances

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(np.atleast_2d(X).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return self._scale(X[:, self.selected])

    # ------------------------------------------------------------------ zones
    def locate(self, X):
        Z = self.transform(X)
        zone = self.km.predict(Z)
        dist = np.linalg.norm(Z - self.km.cluster_centers_[zone], axis=1)
        return zone, dist, dist <= self.radius[zone]

    def surprise(self, X) -> np.ndarray:
        """Unsupervised per-test score: distance to nearest centroid / zone radius (>1 = outside)."""
        zone, dist, _ = self.locate(X)
        return dist / np.maximum(self.radius[zone], 1e-12)

    def risk(self, X, which: str = "rf") -> np.ndarray:
        return self.predictors[which].predict_proba(self.transform(X))[:, 1]

    # ------------------------------------------------------------------ coverage
    def coverage(self, X, classes=None) -> dict:
        classes = list(classes) if classes is not None else [None] * len(np.atleast_2d(X))
        zone, _, inside = self.locate(X)
        test_in = [set() for _ in range(self.k)]
        test_out = [set() for _ in range(self.k)]
        for z, c, ins in zip(zone, classes, inside):
            (test_in if ins else test_out)[z].add(c)
        n_all = len(set(self.all_classes) | set(classes))
        bcc_num = sum(len(test_in[i] & self.train_cls[i]) for i in range(self.k))
        bcc_den = sum(len(self.train_cls[i]) for i in range(self.k))
        ncc_num = sum(len(test_in[i] - self.train_cls[i]) for i in range(self.k))
        ncc_den = sum(n_all - len(self.train_cls[i]) for i in range(self.k))
        ecc_num = sum(len(test_out[i]) for i in range(self.k))
        return {
            "BCC": bcc_num / bcc_den if bcc_den else float("nan"),
            "NCC": ncc_num / ncc_den if ncc_den else float("nan"),
            "ECC": ecc_num / (self.k * n_all),
            "ZC": float(np.mean([len(s) > 0 for s in test_in])),      # label-free: zones entered
            "OZC": float(np.mean([len(s) > 0 for s in test_out])),    # label-free: zones exceeded
        }

    def cell(self, x, cls=None) -> tuple:
        """Coverage cell of one test, used as NewCov signal in coverage-guided testing."""
        zone, _, inside = self.locate(x)
        return ("in" if inside[0] else "out", int(zone[0]), cls)


class AATracker:
    """NewCov for coverage-guided testing: new (in/out, zone, class) cell = BCC, NCC or ECC increases."""

    def __init__(self):
        self.covered = set()

    def new_coverage(self, cell) -> bool:
        return cell not in self.covered

    def add(self, cell):
        self.covered.add(cell)
