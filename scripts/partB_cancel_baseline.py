
import pandas as pd
from sklearn.metrics import accuracy_score

# Load datasets
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

y_train = train["cancelled"]
y_test = test["cancelled"]

# Dummy model: always predicts no cancellation
dummy_predictions = [0] * len(y_test)

dummy_accuracy = accuracy_score(y_test, dummy_predictions)

# No-skill PR-AUC equals positive-class prevalence
no_skill_pr_auc = y_train.mean()

print("CANCELLATION RISK BASELINES")
print("---------------------------")

print(f"Training orders: {len(y_train)}")
print(f"Training cancelled: {(y_train == 1).sum()}")
print(f"Training not cancelled: {(y_train == 0).sum()}")

print(f"\nTesting orders: {len(y_test)}")
print(f"Testing cancelled: {(y_test == 1).sum()}")
print(f"Testing not cancelled: {(y_test == 0).sum()}")

print(f"\nDummy accuracy: {dummy_accuracy:.4f}")
print(f"No-skill PR-AUC: {no_skill_pr_auc:.4f}")

print("\nDummy model cancelled predictions:", sum(dummy_predictions))
