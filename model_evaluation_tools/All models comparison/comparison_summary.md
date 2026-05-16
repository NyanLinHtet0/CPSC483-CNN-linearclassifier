# Model Evaluation Summary

## Summary Table

| Model | Final Train Loss | Final Test Loss | Final Test Accuracy | Loss Reduction | Parameters | Training Time |
|---|---:|---:|---:|---:|---:|---:|
| Adam Optimizer | 0.0000 | 0.0920 | 99.0919% | 100.0000% | 232650 | 420.2790s |
| BatchSGD | 0.0292 | 0.0344 | 98.8453% | 98.5085% | 232650 | 454.3171s |
| BatchSGD with Momentum | 0.0007 | 0.0412 | 98.9686% | 99.9387% | 232650 | 433.2939s |
| CNN Features + SVM Head | 0.0014 | 0.1160 | 98.3632% | 98.5887% | N/A | 1695.7775s |

## Suggested Figure Captions

**Figure 1.** Training loss by epoch. This shows how quickly each implementation reduced cross-entropy loss over the same number of epochs.
File: `charts\01_epoch_train_loss_comparison.png`

**Figure 2.** Test loss by epoch. This helps show whether the model is generalizing rather than only memorizing the training set.
File: `charts\02_epoch_test_loss_comparison.png`

**Figure 3.** Test accuracy by epoch. This provides a direct comparison of classification performance across implementations.
File: `charts\03_test_accuracy_comparison.png`

**Figure 4.** Generalization gap, measured as test loss minus training loss. Values close to zero suggest similar training and test behavior.
File: `charts\04_generalization_gap.png`

**Figure 5.** Smoothed batch loss. This shows the noisier within-epoch optimization behavior that is hidden by epoch averages.
File: `charts\05_batch_loss_smoothed.png`

**Figure 6.** Final test accuracy comparison after the last epoch.
File: `charts\06_final_accuracy_bar.png`

**Figure 7.** Final training and test loss comparison after the last epoch.
File: `charts\07_final_loss_bar.png`

**Figure 8.** Percent reduction in training loss from the first epoch to the final epoch.
File: `charts\08_loss_reduction_bar.png`

**Figure 9.** Training time comparison where timing data is available.
File: `charts\09_training_time_bar.png`

## Draft Paragraph You Can Adapt

The model evaluation results show that the implementations followed very similar learning behavior across the training run. Both the epoch-level loss curves and the test accuracy curves can be used to compare optimization behavior, while the generalization-gap chart helps show whether the model was improving on unseen data rather than only the training set. In this set of runs, the highest final test accuracy was produced by **Adam Optimizer**, reaching approximately **99.0919%**. Because the charts are generated from the saved `metrics.json` files, the results are easier to reproduce and insert into the report than terminal screenshots.

## Notes

- The script does not retrain the models. It reads existing `metrics.json` files.
- Accuracy is reported as a percentage in the tables and charts.
- Parameter count is estimated from the architecture config when enough information is available.
- If a metric is missing from a run, the matching chart is skipped or the missing value is left blank.