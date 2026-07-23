"""
export_onnx.py
Export best PyTorch model (ChurnNet) to ONNX format,
verify correctness, and compare inference speed.
"""

import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort


# ---------------------------------------------------
# Model Architecture (same as Phase 4/5)
# ---------------------------------------------------
class ChurnNet(nn.Module):
    def __init__(self, input_dim):
        super(ChurnNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


def load_test_data():
    X_test = pd.read_csv("data/processed/X_test.csv")
    return X_test


def main():
    print("ONNX export pipeline start aaguthu...\n")

    # Step 1: Load the trained PyTorch model
    X_test = load_test_data()
    input_dim = X_test.shape[1]

    model = ChurnNet(input_dim)
    model.load_state_dict(torch.load("models/saved/pytorch_churn_model.pth"))
    model.eval()
    print("PyTorch model loaded from models/saved/pytorch_churn_model.pth")

    # Step 2: Dummy input (ONNX export ku oru sample input venum, model trace pannurathukku)
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)

    # Step 3: Export to ONNX
    onnx_path = "models/saved/churn_model.onnx"
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,          # Trained weights um export pannuthu
        opset_version=13,             # ONNX version
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},   # Batch size dynamic ah irukanum
            "output": {0: "batch_size"}
        }
    )
    print(f"Model exported to: {onnx_path}")

    # Step 4: Verify ONNX model structure
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model structure verified - no errors.")

    # Step 5: Run inference using ONNX Runtime
    ort_session = ort.InferenceSession(onnx_path)

    X_test_np = X_test.values.astype(np.float32)

    # ONNX Runtime inference
    onnx_inputs = {"input": X_test_np}
    onnx_outputs = ort_session.run(["output"], onnx_inputs)[0]

    # PyTorch inference (comparison ku)
    with torch.no_grad():
        torch_outputs = model(torch.tensor(X_test_np)).numpy()

    # Step 6: Compare outputs (correctness check)
    max_diff = np.max(np.abs(onnx_outputs - torch_outputs))
    print(f"\nMax difference between PyTorch and ONNX outputs: {max_diff:.8f}")
    if max_diff < 1e-4:
        print("SUCCESS: ONNX model outputs match PyTorch model outputs (within tolerance).")
    else:
        print("WARNING: Outputs differ more than expected - please check.")

    # Step 7: Speed comparison (PyTorch vs ONNX Runtime)
    n_runs = 100

    # PyTorch timing
    start = time.time()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(torch.tensor(X_test_np))
    pytorch_time = (time.time() - start) / n_runs

    # ONNX Runtime timing
    start = time.time()
    for _ in range(n_runs):
        _ = ort_session.run(["output"], onnx_inputs)[0]
    onnx_time = (time.time() - start) / n_runs

    print(f"\n{'='*50}")
    print("INFERENCE SPEED COMPARISON (avg per full test set)")
    print(f"{'='*50}")
    print(f"PyTorch avg time : {pytorch_time*1000:.4f} ms")
    print(f"ONNX avg time    : {onnx_time*1000:.4f} ms")
    speedup = pytorch_time / onnx_time
    print(f"Speedup          : {speedup:.2f}x faster with ONNX")


if __name__ == "__main__":
    main()
