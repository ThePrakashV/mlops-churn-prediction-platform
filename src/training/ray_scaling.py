"""
ray_scaling.py
Distributed batch inference using Ray - Sequential vs Parallel comparison
"""

import time
import numpy as np
import pandas as pd
import joblib
import onnxruntime as ort
import ray


# ---------------------------------------------------
# Ray Remote Actor - each worker loads its own ONNX session
# ---------------------------------------------------
@ray.remote
class ChurnPredictor:
    """
    Ray actor - oru independent worker process.
    Ovvoru actor um, apna own ONNX InferenceSession load pannikum.
    """
    def __init__(self, onnx_path, scaler_path):
        self.session = ort.InferenceSession(onnx_path)
        self.scaler = joblib.load(scaler_path)

    def predict_batch(self, X_batch):
        """Oru chunk of customer data ku predictions pannuthu"""
        X_scaled = self.scaler.transform(X_batch).astype(np.float32)
        outputs = self.session.run(["output"], {"input": X_scaled})[0]
        return outputs


# ---------------------------------------------------
# Sequential (single-threaded) baseline
# ---------------------------------------------------
def sequential_predict(X_data, onnx_path, scaler_path):
    session = ort.InferenceSession(onnx_path)
    scaler = joblib.load(scaler_path)

    X_scaled = scaler.transform(X_data).astype(np.float32)
    outputs = session.run(["output"], {"input": X_scaled})[0]
    return outputs


def main():
    print("Ray scaling pipeline start aaguthu...\n")

    # Step 1: Ray initialize pannuthu (local cluster, current machine oda CPU cores use pannum)
    ray.init(ignore_reinit_error=True)
    print(f"Ray initialized. Available resources: {ray.available_resources()}")

    onnx_path = "models/saved/churn_model.onnx"
    scaler_path = "models/saved/scaler.pkl"

    # Step 2: Simulate a LARGE batch (namma existing test data ah repeat panni periya batch pannuvom)
    X_test = pd.read_csv("data/processed/X_test.csv").values
    X_large_batch = np.tile(X_test, (50, 1))  # 1000 rows -> 50,000 rows
    print(f"Large batch size: {X_large_batch.shape}")

    # ---------------------------------------------------
    # Sequential Inference (baseline)
    # ---------------------------------------------------
    start = time.time()
    sequential_output = sequential_predict(X_large_batch, onnx_path, scaler_path)
    sequential_time = time.time() - start
    print(f"\nSequential inference time: {sequential_time:.4f} seconds")

    # ---------------------------------------------------
    # Parallel Inference using Ray (split into chunks, distribute across actors)
    # ---------------------------------------------------
    num_workers = 4  # Namma 4 parallel workers create pannuvom
    actors = [ChurnPredictor.remote(onnx_path, scaler_path) for _ in range(num_workers)]

    # Data ah num_workers chunks ah split pannuthu
    chunks = np.array_split(X_large_batch, num_workers)

    start = time.time()
    # Ovvoru actor kum, oru chunk assign pannuthu (parallel ah execute aagum)
    futures = [actors[i].predict_batch.remote(chunks[i]) for i in range(num_workers)]
    results = ray.get(futures)  # Ella workers mudiyum varaikkum wait pannuthu
    parallel_time = time.time() - start

    parallel_output = np.concatenate(results, axis=0)
    print(f"Parallel (Ray, {num_workers} workers) inference time: {parallel_time:.4f} seconds")

    # ---------------------------------------------------
    # Correctness check
    # ---------------------------------------------------
    max_diff = np.max(np.abs(sequential_output - parallel_output))
    print(f"\nMax difference between sequential and parallel outputs: {max_diff:.8f}")
    if max_diff < 1e-4:
        print("SUCCESS: Parallel results match sequential results.")

    # ---------------------------------------------------
    # Speed comparison
    # ---------------------------------------------------
    speedup = sequential_time / parallel_time
    print(f"\n{'='*50}")
    print("SPEED COMPARISON - Sequential vs Ray Parallel")
    print(f"{'='*50}")
    print(f"Sequential time : {sequential_time:.4f}s")
    print(f"Ray Parallel time : {parallel_time:.4f}s")
    print(f"Speedup : {speedup:.2f}x faster with Ray ({num_workers} workers)")

    ray.shutdown()
    print("\nRay shutdown complete.")


if __name__ == "__main__":
    main()
