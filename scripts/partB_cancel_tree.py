
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import average_precision_score

from src.features import build_features
from src.cancel_preprocessing import build_cancel_preprocessor


# --------------------------------------------------
# 1. LOAD TRAINING AND TEST DATA
# --------------------------------------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train = train.drop(columns=["cancelled"])
y_train = train["cancelled"]

X_test = test.drop(columns=["cancelled"])
y_test = test["cancelled"]

freq_counts = train["restaurant_id"].value_counts()

print("TRAINING ROWS:", len(X_train))
print("TEST ROWS:", len(X_test))


# --------------------------------------------------
# 2. BUILD DECISION TREE PIPELINE
# --------------------------------------------------

def build_tree_pipeline(classifier):
    return Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False
            )
        ),
        ("preprocessor", build_cancel_preprocessor()),
        ("classifier", classifier)
    ])


# --------------------------------------------------
# 3. UNPRUNED DECISION TREE
# --------------------------------------------------

print("\n" + "=" * 55)
print("UNPRUNED DECISION TREE")
print("=" * 55)

unpruned_tree = build_tree_pipeline(
    DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    )
)

unpruned_tree.fit(X_train, y_train)

train_prob_unpruned = unpruned_tree.predict_proba(X_train)[:, 1]
test_prob_unpruned = unpruned_tree.predict_proba(X_test)[:, 1]

train_pr_auc_unpruned = average_precision_score(
    y_train, train_prob_unpruned
)

test_pr_auc_unpruned = average_precision_score(
    y_test, test_prob_unpruned
)

print("Training PR-AUC:", round(train_pr_auc_unpruned, 4))
print("Testing PR-AUC:", round(test_pr_auc_unpruned, 4))
print(
    "Train-test PR-AUC gap:",
    round(train_pr_auc_unpruned - test_pr_auc_unpruned, 4)
)


# --------------------------------------------------
# 4. MANUAL ROOT GINI VERIFICATION
# --------------------------------------------------

print("\n" + "=" * 55)
print("ROOT GINI IMPURITY VERIFICATION")
print("=" * 55)

class_proportions = y_train.value_counts(normalize=True)

manual_root_gini = 1 - np.sum(class_proportions ** 2)

library_root_gini = (
    unpruned_tree.named_steps["classifier"].tree_.impurity[0]
)

print("Manual root Gini:", manual_root_gini)
print("Library root Gini:", library_root_gini)

assert abs(manual_root_gini - library_root_gini) < 1e-9

print("Root Gini verification: PASSED")


# --------------------------------------------------
# 5. PRUNED TREE USING TRAINING-ONLY CV
# --------------------------------------------------

print("\n" + "=" * 55)
print("PRUNED TREE: CROSS-VALIDATION")
print("=" * 55)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

folds = list(cv.split(X_train, y_train))

base_tree = build_tree_pipeline(
    DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    )
)

param_grid = {
    "classifier__max_depth": [3, 4, 5, 6, 8, 10],
    "classifier__min_samples_leaf": [5, 10, 20]
}

grid_search = GridSearchCV(
    estimator=base_tree,
    param_grid=param_grid,
    scoring="average_precision",
    cv=folds,
    n_jobs=-1,
    refit=True
)

grid_search.fit(X_train, y_train)

pruned_tree = grid_search.best_estimator_

print("Best parameters:", grid_search.best_params_)
print("Best mean CV PR-AUC:", round(grid_search.best_score_, 4))


# --------------------------------------------------
# 6. PRUNED TREE TRAIN AND TEST RESULTS
# --------------------------------------------------

train_prob_pruned = pruned_tree.predict_proba(X_train)[:, 1]
test_prob_pruned = pruned_tree.predict_proba(X_test)[:, 1]

train_pr_auc_pruned = average_precision_score(
    y_train, train_prob_pruned
)

test_pr_auc_pruned = average_precision_score(
    y_test, test_prob_pruned
)

print("\nPRUNED TREE RESULTS")
print("Training PR-AUC:", round(train_pr_auc_pruned, 4))
print("Testing PR-AUC:", round(test_pr_auc_pruned, 4))
print(
    "Train-test PR-AUC gap:",
    round(train_pr_auc_pruned - test_pr_auc_pruned, 4)
)


# --------------------------------------------------
# 7. PRINT PRUNED TREE RULES
# --------------------------------------------------

feature_data = pruned_tree.named_steps["features"].transform(X_train)

transformed_data = (
    pruned_tree.named_steps["preprocessor"].transform(feature_data)
)

feature_names = (
    pruned_tree.named_steps["preprocessor"].get_feature_names_out()
)

tree_rules = export_text(
    pruned_tree.named_steps["classifier"],
    feature_names=list(feature_names),
    max_depth=4
)

print("\n" + "=" * 55)
print("PRUNED TREE RULES (MAX DEPTH 4)")
print("=" * 55)
print(tree_rules)


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

results = pd.DataFrame([
    {
        "model": "Unpruned Decision Tree",
        "train_pr_auc": train_pr_auc_unpruned,
        "test_pr_auc": test_pr_auc_unpruned,
        "train_test_gap": train_pr_auc_unpruned - test_pr_auc_unpruned
    },
    {
        "model": "Pruned Decision Tree",
        "train_pr_auc": train_pr_auc_pruned,
        "test_pr_auc": test_pr_auc_pruned,
        "train_test_gap": train_pr_auc_pruned - test_pr_auc_pruned
    }
])

results.to_csv(
    "reports/partB_cancel_tree.csv",
    index=False
)

Path("reports/partB_cancel_tree_rules.txt").write_text(
    tree_rules,
    encoding="utf-8"
)

Path("reports/partB_cancel_tree_params.json").write_text(
    json.dumps(grid_search.best_params_, indent=4),
    encoding="utf-8"
)

print("\nSaved:")
print("reports/partB_cancel_tree.csv")
print("reports/partB_cancel_tree_rules.txt")
print("reports/partB_cancel_tree_params.json")
