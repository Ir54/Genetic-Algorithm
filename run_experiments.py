import pandas as pd
import numpy as np
from src.ga_feature_selection import run_experiment
import json
import os

def run_all_experiments():
    """
    Run comprehensive GA parameter experiments and save results
    """
    # Parameter combinations
    population_sizes = [20, 50, 100]
    mutation_rates = [0.1, 0.5, 0.9]
    generation_options = [25, 50, 100]  # Low, Medium, High
    selection_methods = ["tournament", "roulette", "rank"]

    all_results = []

    print("Starting Comprehensive GA Parameter Experiments...")
    print("=" * 60)
    print(f"Total experiments: {len(population_sizes) * len(mutation_rates) * len(generation_options) * len(selection_methods)}")
    print("=" * 60)

    experiment_count = 0
    total_experiments = len(population_sizes) * len(mutation_rates) * len(generation_options) * len(selection_methods)

    for pop_size in population_sizes:
        for mut_rate in mutation_rates:
            for n_gen in generation_options:
                for sel_method in selection_methods:
                    experiment_count += 1
                    print(f"\nExperiment {experiment_count}/{total_experiments}")
                    print(f"Parameters: Pop={pop_size}, Mut={mut_rate}, Gen={n_gen}, Sel={sel_method}")
                    print("-" * 50)

                    try:
                        result = run_experiment(pop_size, mut_rate, n_gen, sel_method, n_runs=3)
                        all_results.append(result)

                        print("✓ Completed successfully"                        print(".4f"                        print(f"  Selected Features: {result['avg_features']:.1f}")
                        print(f"  Std Fitness: {result['std_fitness']:.4f}")

                    except Exception as e:
                        print(f"✗ Failed: {str(e)}")
                        continue

    # Save results to CSV
    results_df = pd.DataFrame([{
        'population_size': r['params']['pop_size'],
        'mutation_rate': r['params']['mut_rate'],
        'generations': r['params']['generations'],
        'selection': r['params']['selection'],
        'avg_fitness': r['avg_fitness'],
        'avg_features': r['avg_features'],
        'std_fitness': r['std_fitness']
    } for r in all_results])

    results_df.to_csv('../results/experiment_results.csv', index=False)

    # Save detailed results to JSON
    with open('../results/detailed_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    # Find and display best configuration
    best_result = max(all_results, key=lambda x: x['avg_fitness'])

    print("\n" + "=" * 60)
    print("🎯 BEST CONFIGURATION FOUND:")
    print("=" * 60)
    print(f"Parameters: {best_result['params']}")
    print(".4f"    print(f"Selected Features: {best_result['avg_features']:.1f}")
    print(f"Standard Deviation: {best_result['std_fitness']:.4f}")
    print("=" * 60)

    # Summary statistics
    print("\n📊 EXPERIMENT SUMMARY:")
    print(f"Total experiments completed: {len(all_results)}")
    print(".4f"    print(".4f"    print(".1f"    print(".1f"
    # Best configurations by category
    print("\n🏆 BEST BY CATEGORY:")
    for param_name in ['population_size', 'mutation_rate', 'generations', 'selection']:
        best_by_param = results_df.loc[results_df.groupby(param_name)['avg_fitness'].idxmax()]
        print(f"\nBest {param_name}:")
        for _, row in best_by_param.iterrows():
            print(f"  {param_name}={row[param_name]}: Fitness={row['avg_fitness']:.4f}")

    return results_df, all_results

def analyze_results(results_df):
    """
    Perform statistical analysis on results
    """
    print("\n📈 STATISTICAL ANALYSIS:")
    print("=" * 40)

    # ANOVA-like analysis (simple version)
    for param in ['population_size', 'mutation_rate', 'generations', 'selection']:
        groups = [group['avg_fitness'].values for name, group in results_df.groupby(param)]
        if len(groups) > 1:
            means = [np.mean(g) for g in groups]
            stds = [np.std(g) for g in groups]
            param_values = list(results_df[param].unique())

            print(f"\n{param.upper()} impact:")
            for val, mean, std in zip(param_values, means, stds):
                print(".4f")

    # Correlation analysis
    correlation = results_df[['population_size', 'mutation_rate', 'generations', 'avg_fitness', 'avg_features']].corr()
    print("
📊 CORRELATION MATRIX:")
    print(correlation.round(3))

if __name__ == "__main__":
    # Create results directory if it doesn't exist
    os.makedirs('../results', exist_ok=True)

    # Run all experiments
    results_df, detailed_results = run_all_experiments()

    # Perform analysis
    analyze_results(results_df)

    print("\n✅ All experiments completed!")
    print("📁 Results saved to ../results/")
    print("   - experiment_results.csv: Summary results")
    print("   - detailed_results.json: Detailed run data")
    print("\n🔬 Next steps:")
    print("   1. Run: python analysis_plots.py")
    print("   2. Generate your report using the results")
    print("   3. Include plots and analysis in your submission")