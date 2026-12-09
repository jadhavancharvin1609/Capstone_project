# Part B Stage 3 — Neural cancellation challenger

Preprocessing: the fitted Stage 2 feature builder and transformer are reused; transformed matrices are dense. Train/validation split is stratified 80/20 with seed 42. Device: cpu.

Architecture: 32 -> 64 -> 32 -> 1; each hidden linear layer is followed by batch normalization and then ReLU; output is logits only. All linear weights use He/Kaiming initialization. Formula parameter count: **4,417**; PyTorch parameter sum: **4,417** (assertion passed).

Training uses weighted BCEWithLogitsLoss (positive weight=14.2774), Adam, batch size 256, shuffled minibatches, ReduceLROnPlateau, early stopping patience 8, and a 60-epoch cap. Each batch follows zero gradients -> forword -> loss -> backward -> optimizer step. Evaluation has gradients disabled. Best validation Pr-AUC=0.257809 at epoch 6; stopped at epoch 14. Reloaded checkpoint maximum validation-logit difference=0.000 (assertion <1e-6 passed).

## Epoch history

| epoch | train_bce_loss | validation_pr_auc | learning_rate |
| --- | --- | --- | --- |
| 1 |1.431745 |0.150352 |0.001000 |
| 2 |1.160314 |0.215382 |0.001000 |
| 3 |1.097324 |0.230629 |0.001000 |
| 4 |1.064527 |0.242185 |0.001000 |
| 5 |1.031848 |0.244406 |0.001000 |
| 6 |1.009194 |0.257809 |0.001000 |
| 7 |0.993095 |0.250989 |0.001000 |
| 8 |0.973329 |0.248745 |0.001000 |
| 9 |0.952531 |0.249234 |0.001000 |
| 10 |0.940836 |0.251877 |0.000500 |
| 11 |0.927721 |0.247271 |0.000500 |
| 12 |0.915160 |0.249443 |0.000500 |
| 13 |0.910409 |0.250074 |0.000500 |
| 14 |0.904353 |0.247022 |0.000250 |

## Test comparison at Stage 2 cost threshold

Both models use threshold 0.10, selected using Stage 2 training out-of-fold probabilities only. Confusion cells (TN/FP/FN/TP): Stage 2 1891/344/65/92; MLP 90/2145/1/156.

| model | pr_auc | recall | precision | cost_inr_per_1000 |
| --- | --- | --- | --- | --- |
| Stage 2 best |0.340469 |0.585987 |0.211009 |5418.060201 |
| Neural network |0.290428 |0.993631 |0.067797 |13501.254181 |

## Recommendation

Serve the selected Stage 2 logistic pipeline. At threshold 0.10, the Stage 2 model scored PR-AUC 0.340, recall 0.586, precision 0.211, and INR 5418 per 1,000 orders; the MLP scores 0.290, 0.994, 0.068, and INR 13501. The MLP catches more cancellations but its false-positive load makes operating cost much higher. The logistic pipeline is easier to audit through its coefficients; the neural network is less transparent. Reconsider the MLP only if its recall gain can be achieved at a substantially lower cost.
