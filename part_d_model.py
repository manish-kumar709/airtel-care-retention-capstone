"""Part D: churn model, leakage check and outreach threshold. random_state / seed is 42 everywhere.
Run: python part_d_model.py   (reads outputs/subscriber_features.csv in its file order, never sorts or shuffles it)"""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CANDIDATES = NUMERIC + ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]
CONTACT_COST, RETAIN_RATE, VALUE = 500, 0.35, 4800
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]  # 0.10, 0.15, ..., 0.70


def make_lr(**kw):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=SEED, **kw))


def cv5():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("outputs/subscriber_features.csv")
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    y = df["churned"]
    X = pd.get_dummies(df[CANDIDATES], columns=["line", "contract"], drop_first=True).astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    # ---- Task 1: split and baseline
    summary = {"train_rows": len(X_train), "test_rows": len(X_test), "train_churners": int(y_train.sum()),
               "test_churners": int(y_test.sum()),
               "lazy_accuracy": round(float((y_test == 0).mean()), 4), "lazy_recall": 0}

    # ---- Task 2: leakage hunt
    scan_frame = df[NUMERIC].copy()
    scan_frame["avg_resolution_hours"] = scan_frame["avg_resolution_hours"].fillna(
        scan_frame["avg_resolution_hours"].median())
    scan_frame["retention_offer_declined"] = df["retention_offer_declined"]
    scan_frame["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
    rows = []
    for col in scan_frame.columns:
        a = roc_auc_score(y, scan_frame[col])
        auc = max(a, 1 - a)
        rows.append((col, round(auc, 4), bool(auc >= 0.90)))
    pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
        "outputs/leakage_scan.csv", index=False)

    X_leak = X.assign(retention_offer_declined=df["retention_offer_declined"].astype(float),
                      cancellation_reason=df["cancellation_reason"].notna().astype(float))
    comp = []
    for variant, frame in [("clean", X), ("with_leaks", X_leak)]:
        model = make_lr().fit(frame.loc[X_train.index], y_train)
        auc = roc_auc_score(y_test, model.predict_proba(frame.loc[X_test.index])[:, 1])
        coef = np.abs(model[-1].coef_[0])
        top = coef.argmax()
        comp.append((variant, round(auc, 4), round(float(coef[top]), 4),
                     round(float(np.median(np.delete(coef, top))), 4)))
    pd.DataFrame(comp, columns=["variant", "test_auc", "largest_abs_coefficient",
                                "median_abs_other_coefficients"]).to_csv(
        "outputs/leakage_model_comparison.csv", index=False)

    # ---- Task 3: sixteen models, 5-fold CV on the training rows
    models = {"lr": LogisticRegression(max_iter=1000, random_state=SEED)}
    for k in (3, 5, 7, 9, 11):
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for lr in (0.1, 0.5):
        models["gb_lr%s" % lr] = GradientBoostingClassifier(learning_rate=lr, max_depth=3, n_estimators=100,
                                                            random_state=SEED)
    out = []
    for name, model in models.items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        cv = cross_validate(pipe, X_train, y_train, cv=cv5(), return_train_score=True,
                            scoring={"f1": "f1", "auc": "roc_auc", "acc": "accuracy"})
        auc_m, auc_s = cv["test_auc"].mean(), cv["test_auc"].std(ddof=1)
        out.append((name, cv["test_f1"].mean(), cv["test_f1"].std(ddof=1), auc_m, auc_s,
                    auc_m - 2 * auc_s, auc_m + 2 * auc_s, cv["test_acc"].mean(), cv["train_acc"].mean(),
                    cv["fit_time"].mean()))
    pd.DataFrame(out, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low",
                               "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean",
                               "fit_seconds_mean"]).round(4).to_csv("outputs/model_comparison.csv", index=False)

    # ---- Task 4: imbalance three ways (imputer and scaler fitted on training rows only)
    imputer, scaler = SimpleImputer(strategy="median"), StandardScaler()
    Xtr = scaler.fit_transform(imputer.fit_transform(X_train))
    Xte = scaler.transform(imputer.transform(X_test))
    Xsm, ysm = SMOTE(random_state=SEED).fit_resample(Xtr, y_train)  # training rows only, never the test rows
    summary["smote_train_rows"] = len(ysm)
    summary["smote_train_churners"] = int(ysm.sum())
    variants = [("none", LogisticRegression(max_iter=1000, random_state=SEED), Xtr, y_train),
                ("class_weight_balanced", LogisticRegression(max_iter=1000, random_state=SEED,
                                                              class_weight="balanced"), Xtr, y_train),
                ("smote", LogisticRegression(max_iter=1000, random_state=SEED), Xsm, ysm)]
    imb = []
    for name, model, A, b in variants:
        model.fit(A, b)
        prob = model.predict_proba(Xte)[:, 1]
        pred = (prob >= 0.5).astype(int)
        imb.append((name, accuracy_score(y_test, pred), precision_score(y_test, pred), recall_score(y_test, pred),
                    f1_score(y_test, pred), roc_auc_score(y_test, prob)))
    pd.DataFrame(imb, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4).to_csv(
        "outputs/imbalance_comparison.csv", index=False)
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ---- Task 5: threshold chosen by money
    lr = make_lr().fit(X_train, y_train)
    prob = lr.predict_proba(X_test)[:, 1]
    yt = y_test.to_numpy()

    def table(cost):
        rows = []
        for t in THRESHOLDS:
            contact = prob >= t
            tp, fp = int((contact & (yt == 1)).sum()), int((contact & (yt == 0)).sum())
            fn = int((~contact & (yt == 1)).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn)
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            net = tp * RETAIN_RATE * VALUE - (tp + fp) * cost
            rows.append((t, tp, fp, fn, precision, recall, f1, net))
        return pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1",
                                           "net_value_inr"])

    tab = table(CONTACT_COST)
    tab.round(4).to_csv("outputs/threshold_table.csv", index=False)
    best = int(tab["net_value_inr"].to_numpy().argmax())
    best_f1 = int(tab["f1"].to_numpy().argmax())  # first maximum = lower threshold on a tie
    chosen = {"threshold": float(tab.loc[best, "threshold"]), "net_value_inr": round(float(tab.loc[best, "net_value_inr"]), 2),
              "f1_optimal_threshold": float(tab.loc[best_f1, "threshold"]),
              "net_value_at_f1_optimal_inr": round(float(tab.loc[best_f1, "net_value_inr"]), 2)}
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)
    doubled = table(2 * CONTACT_COST)[["threshold", "net_value_inr"]].rename(
        columns={"net_value_inr": "net_value_inr_contact_cost_1000"})
    doubled.round(2).to_csv("outputs/threshold_cost_doubled.csv", index=False)

    # ---- Task 6: read the model and score everyone out-of-fold
    pd.DataFrame({"feature": X.columns, "coefficient": lr[-1].coef_[0]}).round(4).to_csv(
        "outputs/lr_coefficients.csv", index=False)
    oof = cross_val_predict(make_lr(), X, y, cv=cv5(), method="predict_proba")[:, 1].round(4)
    T = chosen["threshold"]
    band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
    pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof, "risk_band": band}).to_csv(
        "outputs/churn_scores.csv", index=False)
    order = ["High", "Medium", "Low"]
    counts = pd.Series(band).value_counts()
    rates = pd.Series(y.to_numpy()).groupby(band).mean()
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump({"oof_roc_auc": round(float(roc_auc_score(y, oof)), 4), "threshold": T,
                   "rows_per_band": {b: int(counts.get(b, 0)) for b in order},
                   "churn_rate_per_band": {b: round(float(rates.get(b, 0.0)), 4) for b in order}}, f, indent=2)
    print("done; chosen threshold", T)


if __name__ == "__main__":
    main()
