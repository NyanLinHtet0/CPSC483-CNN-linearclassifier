# Report Insert Plan

Your draft report already has a Results and Findings section with screenshot-style figures. This evaluator gives you cleaner output figures that can replace or support those screenshots.

## Best Figures to Insert

Use these first:

1. `example_output/charts/03_test_accuracy_comparison.png`
   - Best high-level performance chart.
   - Good for showing that PyTorch and NumPy behave almost the same when they use the same architecture and initialization.

2. `example_output/charts/01_epoch_train_loss_comparison.png`
   - Best optimization chart.
   - Shows whether both implementations reduce training loss at the same rate.

3. `example_output/charts/02_epoch_test_loss_comparison.png`
   - Best generalization chart.
   - Shows that the model also improves on the test set.

4. `example_output/charts/04_generalization_gap.png`
   - Good if you want a more technical discussion.
   - Lower absolute gap means training and test behavior are close.

5. `example_output/charts/05_batch_loss_smoothed.png`
   - Good for explaining SGD noise and batch-level behavior.
   - This is more technical, so only include it if you want more depth.

## Suggested Report Paragraph

The comparison between the NumPy multicore implementation and the PyTorch implementation shows that both models followed almost the same training behavior when using the same architecture and initialization. The training loss and test loss decreased at similar rates across the ten epochs, suggesting that the PyTorch implementation preserved the intended structure of the NumPy model rather than changing the learning behavior. The final test accuracies were also nearly identical, with PyTorch reaching 92.56% and NumPy reaching 92.51%. This result supports the use of PyTorch as a faster and more scalable implementation while keeping the mathematical structure of the original CNN consistent.

## Suggested Caption Style

Figure X. Training and test performance comparison between the NumPy multicore CNN and the PyTorch CNN using the same architecture. The curves show that both implementations follow similar loss and accuracy trends across ten epochs.

## What These Charts Are Good For

- They are cleaner than terminal screenshots.
- They are reproducible because they come from saved `metrics.json` files.
- They make your report look more like an experimental comparison instead of only a development log.
- They support your transition from a from-scratch NumPy implementation to a PyTorch implementation.
