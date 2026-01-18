"""
Training script for Vola-BERT on S&P 500 HOURLY DATA
Following ICAIF 2025 Paper: "Repurposing Language Models for FX Volatility Forecasting"

This script implements:
1. Multiple forecast horizons: (40→5), (50→10), (60→20)
2. Naive baseline comparison (last-value persistence)
3. Data-scarce scenario (10% of training data)
4. rMAE and rMSE metrics (relative to naive baseline)

The goal is to prove Vola-BERT's effectiveness on S&P 500 data,
not just FX data as in the original paper.
"""

import os
import sys
from src import mydataset
import torch
import numpy as np
from torch.utils.data import DataLoader

# Add paths for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
sys.path.insert(0, os.path.join(current_dir, "src"))

# Import model components
import src.model_bert as model_module
import src.trainer as trainer_module
from dataset_sp500_hourly import Dataset_SP500_Hourly

Vola_BERT = model_module.Vola_BERT
Trainer = trainer_module.Trainer


# ================== NAIVE BASELINE (Critical for Paper Comparison) ==================

class NaiveBaseline:
    """
    Naive baseline: persistence model that predicts the last observed volatility
    
    This is the baseline used in the paper (Table 2 and Table 3).
    rMAE and rMSE are calculated by dividing model errors by naive baseline errors.
    
    The naive baseline serves as a sanity check:
    - If rMAE < 1.0: Model is better than naive
    - If rMAE > 1.0: Model is worse than naive (problem!)
    """
    
    def __init__(self):
        self.name = "Naive (Last Value)"
    
    def evaluate(self, dataset):
        """Evaluate naive baseline on the given dataset."""
    
        predictions = []
        targets = []
    
        print(f"\nEvaluating {self.name} on {len(dataset)} samples...")
    
        for i in range(len(dataset)):
            (seq_x, tokens), seq_y = dataset[i]
        
        # Last volatility (scaled) - first feature, last timestep
            last_vola = seq_x[0, -1].item()
        
        # Repeat for forecast horizon
            horizon = seq_y.shape[1]
            naive_pred = torch.full((1, horizon), last_vola)
        
            predictions.append(naive_pred)
            targets.append(seq_y)
    
    # Stack
        predictions = torch.cat(predictions, dim=0)
        targets = torch.cat(targets, dim=0)

                # Calculate metrics
        mae = torch.mean(torch.abs(predictions - targets)).item()
        mse = torch.mean((predictions - targets) ** 2).item()

        print(f"  MAE: {mae:.6f}")
        print(f"  MSE: {mse:.6f}")

        return {"MAE": mae, "MSE": mse}


# ================== EVALUATION METRICS ==================

def calculate_relative_metrics(model_mae, model_mse, naive_mae, naive_mse):
    """
    Calculate rMAE and rMSE as used in the paper
    
    rMAE = model_MAE / naive_MAE
    rMSE = model_MSE / naive_MSE
    
    Values < 1.0 indicate the model outperforms naive baseline
    The paper's Vola-BERT achieves rMAE around 0.65-0.70 (35-30% better than naive)
    """
    rmae = model_mae / naive_mae
    rmse = model_mse / naive_mse
    
    return rmae, rmse


# ================== TRAINING FUNCTION ==================

def train_volabert_single_config(config, data_scenario="full"):
    """
    Train Vola-BERT for a single configuration (lookback, forecast)
    
    Args:
        config: Dictionary with lookback, forecast, and other hyperparameters
        data_scenario: "full" (100% training data) or "scarce" (10% training data)
        
    Returns:
        Dictionary with results including model and naive baseline metrics
    """
    
    print("\n" + "=" * 80)
    print(f"Training Configuration: {config['lookback']}→{config['forecast']}")
    print(f"Data Scenario: {data_scenario.upper()}")
    print("=" * 80)
    
    # Determine fine-tuning percentage based on scenario
    fine_tuning_pct = None if data_scenario == "full" else 0.1
    
    # ========== STEP 1: Load Datasets ==========
    print("\nLoading datasets...")
    
    train_dataset = Dataset_SP500_Hourly(
        root_path=config["root_path"],
        flag="train",
        size=(config["lookback"], config["forecast"]),
        features=config["features"],
        use_technical=config["use_technical"],
        use_events=config["use_events"],
        use_interday=config["use_interday"],
        use_explainable=config["use_explainable"],
        fine_tuning_pct=fine_tuning_pct,  # None for full, 0.1 for scarce
        scaler=None,
        use_volume_state=config["use_volume_state"],
    )
    
    # Get shared scaler from training set
    shared_scaler = train_dataset.scaler
    
    val_dataset = Dataset_SP500_Hourly(
        root_path=config["root_path"],
        flag="val",
        size=(config["lookback"], config["forecast"]),
        features=config["features"],
        use_technical=config["use_technical"],
        use_events=config["use_events"],
        use_interday=config["use_interday"],
        use_explainable=config["use_explainable"],
        fine_tuning_pct=None,
        scaler=shared_scaler,
        use_volume_state=config["use_volume_state"],
    )
    
    test_dataset = Dataset_SP500_Hourly(
        root_path=config["root_path"],
        flag="test",
        size=(config["lookback"], config["forecast"]),
        features=config["features"],
        use_technical=config["use_technical"],
        use_events=config["use_events"],
        use_interday=config["use_interday"],
        use_explainable=config["use_explainable"],
        fine_tuning_pct=None,
        scaler=shared_scaler,
        use_volume_state=config["use_volume_state"],
    )
    
    print(f"✓ Train: {len(train_dataset)} samples")
    print(f"✓ Val:   {len(val_dataset)} samples")
    print(f"✓ Test:  {len(test_dataset)} samples")
    
    # ========== STEP 2: Evaluate Naive Baseline ==========
    print("\n" + "-" * 80)
    print("Evaluating Naive Baseline")
    print("-" * 80)
    
    naive_model = NaiveBaseline()
    naive_results = naive_model.evaluate(test_dataset)
    
    # ========== STEP 3: Setup Vola-BERT Model ==========
    print("\n" + "-" * 80)
    print("Setting up Vola-BERT Model")
    print("-" * 80)
    
    # Infer number of input features from sample
    sample_x, sample_y = train_dataset[0]
    if isinstance(sample_x, tuple):
        num_series = sample_x[0].shape[0]
    else:
        num_series = sample_x.shape[0]
    
    print(f"✓ Input features: {num_series}")
    print(f"✓ Lookback: {config['lookback']} hours")
    print(f"✓ Forecast: {config['forecast']} hours")
    print(f"✓ BERT layers: {config['n_layer']}")
    
    # Semantic tokens configuration
    semantic_tokens = {
        "market_session": 4,  # None, Early, Mid, Late
        "event": 3,           # NONE, MEDIUM, HIGH
    }
    
    # Create model
    model = Vola_BERT(
        num_series=num_series,
        input_len=config["lookback"],
        pred_len=config["forecast"],
        n_layer=config["n_layer"],
        revin=True,
        semantic_tokens=semantic_tokens,
    )
    
    print(f"\n✓ Model parameters:")
    print(f"  Total:     {model.num_params['total']:,}")
    print(f"  Trainable: {model.num_params['grad']:,}")
    
    # ========== STEP 4: Train Model ==========
    print("\n" + "-" * 80)
    print("Training Vola-BERT")
    print("-" * 80)
    
    use_amp = torch.cuda.is_available()
    checkpoint_dir = f"checkpoints_sp500_{config['lookback']}to{config['forecast']}_{data_scenario}"
    
    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    trainer = Trainer(
        model=model,
        use_amp=use_amp,
        features=config["features"],
        inverse=False,
        save_path=checkpoint_dir,
        patience=config["patience"],
        verbose=True,
    )
    
    trainer.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=config["batch_size"],
        max_epochs=config["max_epochs"],
        lr=config["lr"],
    )
    
    # ========== STEP 5: Test Model ==========
    print("\n" + "-" * 80)
    print("Evaluating Vola-BERT on Test Set")
    print("-" * 80)
    
    model_mae = trainer.test(
        test_dataset=test_dataset,
        batch_size=config["batch_size"],
    )
    
    # Calculate MSE separately (trainer only returns MAE)
    model.eval()
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)
    mse_list = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            
            # Forward pass
            outputs = model((batch_x))
            batch_y = batch_y.to(outputs.device)
            # Calculate MSE
            mse = torch.mean((outputs - batch_y) ** 2)
            mse_list.append(mse.item())
    
    model_mse = np.mean(mse_list)
    
    print(f"\nVola-BERT Test MAE: {model_mae:.6f}")
    print(f"Vola-BERT Test MSE: {model_mse:.6f}")
    
    # ========== STEP 6: Calculate Relative Metrics ==========
    print("\n" + "-" * 80)
    print("Calculating Relative Metrics (vs Naive Baseline)")
    print("-" * 80)
    
    rmae, rmse = calculate_relative_metrics(
        model_mae, model_mse,
        naive_results["MAE"], naive_results["MSE"]
    )
    
    print(f"\nrMAE = {rmae:.4f} (lower is better)")
    print(f"rMSE = {rmse:.4f} (lower is better)")

    if rmae < 1.0:
        improvement = (1 - rmae) * 100
        print(f"\nVola-BERT is {improvement:.1f}% better than naive baseline!")
    else:
        degradation = (rmae - 1) * 100
        print(f"\nVola-BERT is {degradation:.1f}% worse than naive baseline")
    
    # ========== Return Results ==========
    results = {
        "config": config,
        "data_scenario": data_scenario,
        "naive_mae": naive_results["MAE"],
        "naive_mse": naive_results["MSE"],
        "model_mae": model_mae,
        "model_mse": model_mse,
        "rmae": rmae,
        "rmse": rmse,
        "checkpoint_dir": checkpoint_dir,
    }
    
    return results


# ================== MAIN ENTRY POINT ==================

def main():
    """
    Main training pipeline
    
    Trains Vola-BERT on multiple horizons following the paper:
    - (40→5): Short-term forecasting
    - (50→10): Medium-term forecasting
    - (60→20): Long-term forecasting
    
    For each horizon, tests both:
    - Full data scenario (100% of training data)
    - Data-scarce scenario (10% of training data)
    """
    
    print("\n" + "=" * 80)
    print("Vola-BERT Training on S&P 500 Hourly Data")
    print("Following ICAIF 2025 Paper Methodology")
    print("=" * 80)
    
    # Base configuration (shared across all experiments)
    base_config = {
        "root_path": current_dir,
        "n_layer": 4,               # BERT layers
        "batch_size": 32,
        "max_epochs": 50,
        "lr": 1e-4,
        "patience": 10,
        "features": "MS",           # Multivariate to univariate
        "use_technical": True,
        "use_events": True,
        "use_interday": True,
        "use_explainable": True,
        "use_volume_state": False,
    }
    
    # Horizons to test (matching paper Table 2 and Table 3)
    horizons = [
        {"lookback": 40, "forecast": 5},    # Short-term
        {"lookback": 50, "forecast": 10},   # Medium-term
        {"lookback": 60, "forecast": 20},   # Long-term
    ]
    
    # Store all results
    all_results = []
    
    # Train on each horizon and data scenario
    for horizon in horizons:
        # Merge horizon into base config
        config = {**base_config, **horizon}
        
        # Full-data scenario
        print("FULL DATA SCENARIO (100% training data)")
        results_full = train_volabert_single_config(config, data_scenario="full")
        all_results.append(results_full)
        
        # Data-scarce scenario
        print("DATA-SCARCE SCENARIO (10% training data)")
        results_scarce = train_volabert_single_config(config, data_scenario="scarce")
        all_results.append(results_scarce)
    
    # ========== Print Summary Table ==========
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE - RESULTS SUMMARY")
    print("=" * 80)
    
    print("\nResults saved to: vola_bert_sp500_results.txt")
    
    # Save detailed results
    with open("vola_bert_sp500_results.txt", "w") as f:
        f.write("=" * 80 + "\n")
        f.write("Vola-BERT on S&P 500 Hourly Data - Results Summary\n")
        f.write("=" * 80 + "\n\n")
        
        for result in all_results:
            f.write(f"\nConfiguration: {result['config']['lookback']}→{result['config']['forecast']}\n")
            f.write(f"Data Scenario: {result['data_scenario'].upper()}\n")
            f.write("-" * 80 + "\n")
            f.write(f"Naive Baseline MAE: {result['naive_mae']:.6f}\n")
            f.write(f"Naive Baseline MSE: {result['naive_mse']:.6f}\n")
            f.write(f"Vola-BERT MAE:      {result['model_mae']:.6f}\n")
            f.write(f"Vola-BERT MSE:      {result['model_mse']:.6f}\n")
            f.write(f"rMAE:               {result['rmae']:.4f}\n")
            f.write(f"rMSE:               {result['rmse']:.4f}\n")
            f.write(f"Checkpoint:         {result['checkpoint_dir']}/\n")
            f.write("\n")
    
    print("\nAll experiments completed successfully!")
    print("Check 'vola_bert_sp500_results.txt' for detailed results")
    print("Model checkpoints saved in 'checkpoints_sp500_*' directories")

    return all_results


if __name__ == "__main__":
    try:
        results = main()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()