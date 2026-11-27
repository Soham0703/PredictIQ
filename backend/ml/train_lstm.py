"""
PyTorch LSTM Deep Learning Model for Time-Series Degradation & RUL Forecasting
PredictIQ - Intelligent Predictive Maintenance & Failure Forecasting System
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from backend.ml.data_loader import load_raw_data, compute_target_labels, compute_test_target_labels
from backend.ml.feature_engineering import CMAPSSPreprocessor
from backend.ml.metrics import compute_regression_metrics, compute_classification_metrics


class PredictiveMaintenanceLSTM(nn.Module):
    """
    Dual-Head Deep LSTM Network for Joint RUL Forecasting and Failure Probability Estimation.
    Maps temporal degradation sequences directly to health state.
    """
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super(PredictiveMaintenanceLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        # Head 1: RUL continuous regression
        self.rul_head = nn.Linear(64, 1)
        # Head 2: Failure probability classification
        self.fail_head = nn.Sequential(
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor):
        # x: (batch_size, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :] # final time-step representation
        features = self.shared(last_step)
        
        rul_pred = self.rul_head(features).squeeze(-1)
        fail_prob = self.fail_head(features).squeeze(-1)
        
        return rul_pred, fail_prob


def train_lstm(output_dir: str = 'backend/saved_models', epochs: int = 25, batch_size: int = 128):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 60)
    print(f"STAGE: Training PyTorch LSTM Model on {device}")
    print("=" * 60)

    # Load data
    df_train, df_test, df_rul = load_raw_data()
    df_train = compute_target_labels(df_train)
    df_test = compute_test_target_labels(df_test, df_rul)

    train_mask = df_train['unit_nr'] <= 80
    val_mask = df_train['unit_nr'] > 80

    preprocessor = CMAPSSPreprocessor(scaler_type='robust', sequence_length=30)
    X_train, _, df_tr_feat = preprocessor.fit_transform(df_train[train_mask])
    X_val, _, df_val_feat = preprocessor.transform(df_train[val_mask])
    X_test, _, df_te_feat = preprocessor.transform(df_test)

    # Generate sequence datasets
    seq_train, rul_train, fail_train = preprocessor.create_sequences(df_tr_feat, X_train)
    seq_val, rul_val, fail_val = preprocessor.create_sequences(df_val_feat, X_val)
    seq_test_last, rul_test_last, fail_test_last = preprocessor.create_sequences(
        df_te_feat, X_test, is_test_last_cycle_only=True
    )

    print(f"Sequence dimensions: Train={seq_train.shape}, Val={seq_val.shape}, Test_last={seq_test_last.shape}")

    train_dataset = TensorDataset(
        torch.tensor(seq_train, dtype=torch.float32),
        torch.tensor(rul_train, dtype=torch.float32),
        torch.tensor(fail_train, dtype=torch.float32)
    )
    val_dataset = TensorDataset(
        torch.tensor(seq_val, dtype=torch.float32),
        torch.tensor(rul_val, dtype=torch.float32),
        torch.tensor(fail_val, dtype=torch.float32)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    input_dim = seq_train.shape[2]
    model = PredictiveMaintenanceLSTM(input_dim=input_dim, hidden_dim=64, num_layers=2, dropout=0.2).to(device)
    
    mse_loss = nn.MSELoss()
    bce_loss = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    best_val_loss = float('inf')
    best_weights_path = os.path.join(output_dir, 'lstm_model.pt')

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_rul, batch_fail in train_loader:
            batch_x = batch_x.to(device)
            batch_rul = batch_rul.to(device)
            batch_fail = batch_fail.to(device)

            optimizer.zero_grad()
            pred_rul, pred_fail = model(batch_x)
            
            # Loss: MSE for RUL + 30 * BCE for failure risk
            loss = mse_loss(pred_rul, batch_rul) + 30.0 * bce_loss(pred_fail, batch_fail)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        train_loss = total_loss / len(train_dataset)

        # Validation phase
        model.eval()
        val_total_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_rul, batch_fail in val_loader:
                batch_x = batch_x.to(device)
                batch_rul = batch_rul.to(device)
                batch_fail = batch_fail.to(device)
                pred_rul, pred_fail = model(batch_x)
                loss = mse_loss(pred_rul, batch_rul) + 30.0 * bce_loss(pred_fail, batch_fail)
                val_total_loss += loss.item() * len(batch_x)

        val_loss = val_total_loss / len(val_dataset)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'input_dim': input_dim,
                'hidden_dim': 64,
                'num_layers': 2,
                'sequence_length': 30
            }, best_weights_path)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch}/{epochs}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} (Best: {best_val_loss:.4f})")

    # Load best model for evaluation
    checkpoint = torch.load(best_weights_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Evaluate on Validation
    with torch.no_grad():
        val_x_t = torch.tensor(seq_val, dtype=torch.float32).to(device)
        pred_rul_val, pred_fail_val = model(val_x_t)
        pred_rul_val = np.clip(pred_rul_val.cpu().numpy(), 0, 125)
        pred_fail_val = pred_fail_val.cpu().numpy()

        # Evaluate on Test Last Cycle Benchmark
        test_x_t = torch.tensor(seq_test_last, dtype=torch.float32).to(device)
        pred_rul_test, pred_fail_test = model(test_x_t)
        pred_rul_test = np.clip(pred_rul_test.cpu().numpy(), 0, 125)
        pred_fail_test = pred_fail_test.cpu().numpy()

    lstm_reg_metrics = {
        'val': compute_regression_metrics(rul_val, pred_rul_val),
        'test_last_cycle': compute_regression_metrics(rul_test_last, pred_rul_test)
    }
    lstm_clf_metrics = {
        'val': compute_classification_metrics(fail_val, pred_fail_val),
        'test_last_cycle': compute_classification_metrics(fail_test_last, pred_fail_test)
    }

    print("\nPyTorch LSTM Regressor Test Metrics (Final Cycle):", lstm_reg_metrics['test_last_cycle'])
    print("PyTorch LSTM Classifier Test Metrics (Final Cycle):", lstm_clf_metrics['test_last_cycle'])

    results = {
        'lstm_regressor': lstm_reg_metrics,
        'lstm_classifier': lstm_clf_metrics
    }
    with open(os.path.join(output_dir, 'lstm_metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print("\nPyTorch LSTM training complete! Saved to", output_dir)
    return results


if __name__ == '__main__':
    train_lstm()
