from __future__ import annotations

from sklearn.linear_model import LogisticRegression


def build_logistic_regression(
    C: float,
    class_weight,
    max_iter: int,
    solver: str,
    penalty: str,
    random_state: int,
) -> LogisticRegression:
    if penalty != "l2":
        raise ValueError("Version 1 supports only L2 Logistic Regression")
    return LogisticRegression(
        # scikit-learn 1.8 represents L2 through l1_ratio=0.0; this avoids
        # the deprecated explicit penalty argument while preserving L2.
        l1_ratio=0.0,
        C=float(C),
        class_weight=class_weight,
        max_iter=int(max_iter),
        solver=solver,
        random_state=int(random_state),
    )
