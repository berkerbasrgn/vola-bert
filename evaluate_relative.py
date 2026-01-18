"""
Calculate relative metrics (rMAE, rMSE) to compare with paper
"""

import numpy as np
import pandas as pd
import torch
from dataset_sp500_hourly import Dataset_SP500_Hourly
import sys
sys.path.insert(0, 'src')
from src.model_bert import Vola_BERT


def calculate_relative_metrics(
        lookback=40,
        forecast=5,
        n_layer=4,
        use_technical=True,
        use_events=True,
        use_interday=True,
        use_explainable=True,
        use_volume_state=False,
        checkpoint_path='checkpoints_sp500/checkpoint.pth',
):
    print("=" * 70)
    print("CALCULATING RELATIVE METRICS (rMAE, rMSE)")
    print("=" * 70)
    # create TRAIN dataset to fit scaler (no need to use all samples here)
    print("\n1. Loading train dataset...")
    train_dataset = Dataset_SP500_Hourly(
        root_path='./',
        flag='train',
        size=(lookback, forecast),
        features='MS',
        use_technical=use_technical,
        use_events=use_events,
        use_interday=use_interday,
        use_explainable=use_explainable,
        fine_tuning_pct=None,
        scaler=None,  # fit new scaler
        use_volume_state=use_volume_state
    )
    scaler = train_dataset.scaler  # fitted scaler
    print(f"   Train samples: {len(train_dataset)}")

    # 1. Load test dataset with shared scaler
    print("\n1. Loading test dataset...")
    test_dataset = Dataset_SP500_Hourly(
        root_path='./',
        flag='test',
        size=(lookback, forecast),
        features='MS',
        use_technical=True,
        use_events=True,
        use_interday=True,
        use_explainable=True,
        fine_tuning_pct=None,
        scaler=scaler,  # use shared scaler
        use_volume_state=use_volume_state
    )
    print(f"   Test samples: {len(test_dataset)}")
    #infer num_series from one sample
    sample_x, sample_y = test_dataset[0]
    if isinstance(sample_x, tuple):
        num_series = sample_x[0].shape[0]
    else:
        num_series = sample_x.shape[0]
    print(f"   Number of input features (N): {num_series}")

    # 4. Load your trained model
    print("\n2. Loading trained Vola-BERT model...")
    semantic_tokens = {
        "market_session": 4,
        "event": 3
    }
    if use_volume_state:
        semantic_tokens["volume_state"] = 3  # LOW, MEDIUM, HIGH
    model = Vola_BERT(
        num_series=num_series,
        input_len=lookback,
        pred_len=forecast,
        n_layer=n_layer,
        revin=True,
        semantic_tokens=semantic_tokens
    )
    state_dict = torch.load(checkpoint_path)
    model.load_state_dict(state_dict)
    model.eval()
    print("   Model loaded successfully!")

    # 3. Collect predictions and targets
    print("\n3. Generating predictions on test set...")
    all_volabert_preds = []
    all_naive_preds = []
    all_targets = []

    # Determine index of prev_vola-1 in feature dimension:
    # It is still the first "prev_vola-1" among INTERDAY_VOLAS,
    # but let's compute it more robustly using the dataset's feature order.
    # We know in dataset_sp500_daily, features columns are built as:
    #   base: ['log_return', 'Volume']
    #   + TECH_INDICATORS (7)
    #   + ECONOMIC_EVENTS (6)
    #   + INTERDAY_VOLAS (5) if use_interday=True
    #
    # So if use_interday:
    #   index_prev_vola1 = total_features - 5
   
    if use_interday:
       PREV_VOLA1_INDEX = num_series - 5
    else:
       PREV_VOLA1_INDEX = None


    # Index of prev_vola-1 in the feature dimension:
    # cols = ['log_return', 'Volume', 7 tech, 6 events, 5 interday]
    # total = 20, last 5 are prev_vola-1..5 → prev_vola-1 is at index 15

    for i in range(len(test_dataset)):
        # Get one sample from dataset
        sample_x, y = test_dataset[i]
        if isinstance(sample_x, tuple):
            x, tokens = sample_x
        else:
            x = sample_x
            tokens = {}

        # x: (N, L) = (20, 40)
        # y: (1, 5) 5 is forecast horizon
        # tokens: {"market_session": int, "event": int}

        # Prepare batch-like inputs (to match training)
        x_batch = x.unsqueeze(0)  # (1, N, L)
        tokens_batch = {k: torch.tensor([v]) for k, v in tokens.items()}

        # Vola-BERT prediction
        with torch.no_grad():
            # pass a SINGLE argument: a tuple (x_batch, tokens_batch)
            volabert_pred = model((x_batch, tokens_batch))
        volabert_pred_np = volabert_pred.squeeze().numpy()  # (5,)

        # NAIVE baseline prediction
        if PREV_VOLA1_INDEX is not None:
            last_observed_vola = x[PREV_VOLA1_INDEX, -1].item()
            naive_pred_np = np.full(forecast, last_observed_vola)
        else:
            last_val = x[-1, -1].item()
            naive_pred_np = np.full(forecast, last_val)

        # Naive prediction: repeat last observed volatility (prev_vola-1)
        target_np = y.squeeze().numpy()  # (5,) forecast is 5
        # Store
        all_volabert_preds.append(volabert_pred_np)
        all_naive_preds.append(naive_pred_np)
        all_targets.append(target_np)

        if (i + 1) % 50 == 0:
            print(f"   Processed {i+1}/{len(test_dataset)} samples...")

    # Convert to arrays
    volabert_preds = np.concatenate(all_volabert_preds)
    naive_preds = np.concatenate(all_naive_preds)
    targets = np.concatenate(all_targets)

    print(f"   Total predictions: {len(volabert_preds)}")

    # 4. Calculate errors
    print("\n4. Calculating errors...")
    volabert_mae = np.mean(np.abs(volabert_preds - targets))
    naive_mae = np.mean(np.abs(naive_preds - targets))

    volabert_mse = np.mean((volabert_preds - targets) ** 2)
    naive_mse = np.mean((naive_preds - targets) ** 2)

    # Relative metrics
    rMAE = volabert_mae / naive_mae
    rMSE = volabert_mse / naive_mse

    mae_improvement = (1 - rMAE) * 100
    mse_improvement = (1 - rMSE) * 100

    # 5. Display results
    print("RESULTS")

    print("\nVOLA-BERT PERFORMANCE:")
    print(f"MAE: {volabert_mae:.6f}")
    print(f"MSE: {volabert_mse:.6f}")

    print("\nNAIVE BASELINE PERFORMANCE:")
    print(f"MAE: {naive_mae:.6f}")
    print(f"MSE: {naive_mse:.6f}")

    print("\nRELATIVE METRICS (vs Naive):")
    print(f"   rMAE: {rMAE:.4f}")
    print(f"   rMSE: {rMSE:.4f}")

    print("\nIMPROVEMENT OVER BASELINE:")
    print(f"   MAE improvement: {mae_improvement:.1f}%")
    print(f"   MSE improvement: {mse_improvement:.1f}%")

    print("\nPAPER'S RESULTS (for comparison):")
    print("   FX data rMAE: 0.60-0.70 (30-40% improvement)")
    print("   FX data rMSE: 0.45-0.55 (45-55% improvement)")

    print("\nINTERPRETATION:")
    if rMAE < 0.7:
        print(f"   EXCELLENT! Your rMAE ({rMAE:.4f}) matches or beats paper's FX results!")
    elif rMAE < 0.85:
        print(f"   GOOD! Your rMAE ({rMAE:.4f}) shows significant improvement over baseline!")
    else:
        print(f"   My rMAE ({rMAE:.4f}) shows modest improvement. Consider tuning.")

    # 6. Save results
    results = {
        'volabert_mae': volabert_mae,
        'naive_mae': naive_mae,
        'rMAE': rMAE,
        'volabert_mse': volabert_mse,
        'naive_mse': naive_mse,
        'rMSE': rMSE,
        'mae_improvement_pct': mae_improvement,
        'mse_improvement_pct': mse_improvement
    }

    df = pd.DataFrame([results])
    df.to_csv('relative_metrics.csv', index=False)
    print("\nResults saved to: relative_metrics.csv")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    calculate_relative_metrics()
