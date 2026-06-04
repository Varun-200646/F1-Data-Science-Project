import sys
sys.path.insert(0, '.')
import os
os.environ["PYTHONIOENCODING"] = "utf-8"

print("Testing imports...")
from src.data_loader import load_circuit_features
from src.clustering import run_pipeline
from src.driver_affinity import compute_affinity
print("All imports OK")

df = load_circuit_features()
print(f"Circuit features loaded: {len(df)} circuits, {len(df.columns)} columns")

result = run_pipeline(df)
cdf = result["circuit_df_clustered"]
print("Cluster distribution:")
for cluster_id, group in cdf.groupby("cluster"):
    circuits = group["circuit_name"].tolist()
    print(f"  Cluster {cluster_id}: {circuits}")

ev = result["pca_explained_variance"]
print(f"\nPCA explained variance: PC1={ev[0]:.1%}, PC2={ev[1]:.1%}, Total={sum(ev):.1%}")
print("\nPipeline test PASSED")
