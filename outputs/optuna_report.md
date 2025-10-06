# Optuna Sweep Report

Best value: 0.281592

Best params:

```json
{
  "model": "cnn_deep",
  "lr": 0.0005,
  "batch_size": 2048,
  "epochs": 13
}
```

Trials:

- #0 state=TrialState.PRUNED value=None params={'model': 'resnet1d50', 'lr': 0.0005, 'batch_size': 2048, 'epochs': 10}
- #1 state=TrialState.COMPLETE value=0.281592 params={'model': 'cnn_deep', 'lr': 0.0005, 'batch_size': 2048, 'epochs': 13}