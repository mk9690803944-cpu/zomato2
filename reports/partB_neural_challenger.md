Early stopping triggered at epoch 16. Best validation PR-AUC: 0.204915.

|   epoch |   train_loss |   val_loss |   val_pr_auc |   learning_rate |
|--------:|-------------:|-----------:|-------------:|----------------:|
|       1 |     1.38825  |    1.24342 |     0.126551 |         0.001   |
|       2 |     1.22698  |    1.17159 |     0.16435  |         0.001   |
|       3 |     1.16375  |    1.13627 |     0.180672 |         0.001   |
|       4 |     1.12125  |    1.1148  |     0.19618  |         0.001   |
|       5 |     1.09472  |    1.11178 |     0.19429  |         0.001   |
|       6 |     1.06813  |    1.10235 |     0.199949 |         0.001   |
|       7 |     1.04908  |    1.10249 |     0.200728 |         0.001   |
|       8 |     1.03047  |    1.10929 |     0.204915 |         0.001   |
|       9 |     1.0188   |    1.11624 |     0.196695 |         0.001   |
|      10 |     1.00283  |    1.11212 |     0.203572 |         0.001   |
|      11 |     0.986828 |    1.12656 |     0.199157 |         0.001   |
|      12 |     0.978712 |    1.13322 |     0.199138 |         0.0005  |
|      13 |     0.958469 |    1.13114 |     0.202143 |         0.0005  |
|      14 |     0.949872 |    1.13219 |     0.203662 |         0.0005  |
|      15 |     0.944025 |    1.14397 |     0.199237 |         0.0005  |
|      16 |     0.941868 |    1.14663 |     0.198949 |         0.00025 |

| Model | PR-AUC | Precision | Recall | Cost per 1000 orders (INR) |
|---|---:|---:|---:|---:|
| Stage 2 Logistic Regression | 0.2555 | 0.2094 | 0.5096 | 5756.69 |
| Neural Network | 0.2317 | 0.0674 | 0.9873 | 13551.42 |



### Task 21: Model Comparison and Recommendation

The Stage 2 Logistic Regression model outperforms the Neural Network in overall business performance. Logistic Regression achieves a higher PR-AUC of 0.2555 compared with 0.2317 for the Neural Network. Its precision is also higher (0.2094 vs 0.0674), while its recall is lower (0.5096 vs 0.9873). Although the Neural Network identifies nearly all cancelled orders, it generates many false positives, resulting in a higher operating cost of ₹13,551.42 per 1,000 orders. Logistic Regression has a substantially lower cost of ₹5,756.69 per 1,000 orders. Therefore, Logistic Regression is recommended for deployment because it offers better precision, stronger PR-AUC, lower operating cost, and greater interpretability. The Neural Network may be reconsidered if maximizing cancellation detection becomes the primary objective.