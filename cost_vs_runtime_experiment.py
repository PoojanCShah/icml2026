import numpy as np
import matplotlib.pyplot as plt
from qkmeans import QKMeansSeeding
from tqdm import tqdm

# Load data and take 10000 points
print("Loading MNIST CLIP dataset...")
X = np.load('/Users/poojanshah/Desktop/icml26/mnist_clip.npy')
X = X[:10000].astype(np.float64)
print(f"Data shape: {X.shape}")

# Configuration
k_values = [10, 50, 75, 100, 200, 300, 400]
anns_methods = ['lsh', 'brute_force', 'hnsw', 'faiss']
n_runs = 3  # Average over multiple runs for stability

results = {method: {'k': [], 'cost': [], 'time': []} for method in anns_methods}

# Run experiments
total_experiments = len(k_values) * len(anns_methods) * n_runs
with tqdm(total=total_experiments, desc="Running experiments") as pbar:
    for k in k_values:
        for method in anns_methods:
            times = []
            costs = []
            for run in range(n_runs):
                seeder = QKMeansSeeding(n_clusters=k, anns=method, random_state=42 + run)
                seeder.fit(X)
                times.append(seeder.seeding_time_)
                costs.append(seeder.inertia_)
                pbar.update(1)
                pbar.set_postfix({'k': k, 'method': method, 'run': run + 1})

            avg_time = np.mean(times)
            avg_cost = np.mean(costs)
            results[method]['k'].append(k)
            results[method]['time'].append(avg_time)
            results[method]['cost'].append(avg_cost)

# Print summary
print("\n" + "=" * 60)
print("Results Summary")
print("=" * 60)
for k in k_values:
    print(f"\nk = {k}:")
    for method in anns_methods:
        idx = results[method]['k'].index(k)
        print(f"  {method:12s}: time={results[method]['time'][idx]:8.2f}ms, cost={results[method]['cost'][idx]:.2e}")

# Plot cost vs runtime
plt.figure(figsize=(10, 6))
markers = {'lsh': 'o', 'brute_force': 's', 'hnsw': '^', 'faiss': 'D'}
colors = {'lsh': '#1f77b4', 'brute_force': '#ff7f0e', 'hnsw': '#2ca02c', 'faiss': '#d62728'}

for method in anns_methods:
    plt.scatter(results[method]['time'], results[method]['cost'],
                label=method.upper(), marker=markers[method], color=colors[method], s=100)
    # Connect points with lines
    sorted_idx = np.argsort(results[method]['k'])
    times_sorted = np.array(results[method]['time'])[sorted_idx]
    costs_sorted = np.array(results[method]['cost'])[sorted_idx]
    plt.plot(times_sorted, costs_sorted, color=colors[method], alpha=0.5, linestyle='--')

    # Annotate with k values
    for i, k in enumerate(results[method]['k']):
        plt.annotate(f'k={k}', (results[method]['time'][i], results[method]['cost'][i]),
                    textcoords="offset points", xytext=(5, 5), fontsize=7, alpha=0.7)

plt.xlabel('Runtime (ms)', fontsize=12)
plt.ylabel('Cost (Inertia)', fontsize=12)
plt.title('Cost vs Runtime: ANNS Methods Comparison\n(MNIST CLIP, n=10000)', fontsize=14)
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/Users/poojanshah/Desktop/icml26/cost_vs_runtime.png', dpi=150)
print(f"\nPlot saved to /Users/poojanshah/Desktop/icml26/cost_vs_runtime.png")
plt.show()
