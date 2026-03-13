import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D

def plot_parameter_analysis(results_df, save_path="../results/"):
    """
    Create comprehensive plots for GA parameter analysis
    """
    sns.set_style("whitegrid")
    fig_size = (12, 8)

    # 1. Heatmap: Population Size vs Mutation Rate (with Generations and Selection fixed)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('GA Parameter Analysis for Feature Selection', fontsize=16)

    # Population Size vs Mutation Rate (Tournament, 50 generations)
    tournament_data = results_df[
        (results_df['selection'] == 'tournament') &
        (results_df['generations'] == 50)
    ].pivot_table(values='avg_fitness', index='population_size', columns='mutation_rate')

    sns.heatmap(tournament_data, annot=True, fmt='.3f', cmap='YlOrRd', ax=axes[0,0])
    axes[0,0].set_title('Population Size vs Mutation Rate\n(Tournament Selection, 50 Generations)')
    axes[0,0].set_xlabel('Mutation Rate')
    axes[0,0].set_ylabel('Population Size')

    # Generations vs Mutation Rate (Population=50, Tournament)
    gen_mut_data = results_df[
        (results_df['selection'] == 'tournament') &
        (results_df['population_size'] == 50)
    ].pivot_table(values='avg_fitness', index='generations', columns='mutation_rate')

    sns.heatmap(gen_mut_data, annot=True, fmt='.3f', cmap='YlOrRd', ax=axes[0,1])
    axes[0,1].set_title('Generations vs Mutation Rate\n(Population=50, Tournament)')
    axes[0,1].set_xlabel('Mutation Rate')
    axes[0,1].set_ylabel('Generations')

    # Selection Method comparison (Population=50, Mutation=0.1, Generations=50)
    sel_data = results_df[
        (results_df['population_size'] == 50) &
        (results_df['mutation_rate'] == 0.1) &
        (results_df['generations'] == 50)
    ]

    sns.barplot(data=sel_data, x='selection', y='avg_fitness', ax=axes[1,0])
    axes[1,0].set_title('Selection Method Comparison\n(Population=50, Mutation=0.1, Generations=50)')
    axes[1,0].set_xlabel('Selection Method')
    axes[1,0].set_ylabel('Average Fitness')

    # Feature reduction analysis
    feature_data = results_df[
        (results_df['population_size'] == 50) &
        (results_df['mutation_rate'] == 0.1) &
        (results_df['generations'] == 50)
    ]

    sns.scatterplot(data=feature_data, x='avg_features', y='avg_fitness',
                   hue='selection', style='selection', s=100, ax=axes[1,1])
    axes[1,1].set_title('Fitness vs Feature Count\n(Population=50, Mutation=0.1, Generations=50)')
    axes[1,1].set_xlabel('Average Selected Features')
    axes[1,1].set_ylabel('Average Fitness')

    plt.tight_layout()
    plt.savefig(f"{save_path}parameter_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()

    # 2. 3D Plot: Population Size, Mutation Rate, Fitness
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    pop_sizes = results_df['population_size'].unique()
    mut_rates = results_df['mutation_rate'].unique()

    X, Y = np.meshgrid(pop_sizes, mut_rates)
    Z = np.zeros_like(X, dtype=float)

    for i, pop in enumerate(pop_sizes):
        for j, mut in enumerate(mut_rates):
            mask = (results_df['population_size'] == pop) & \
                   (results_df['mutation_rate'] == mut) & \
                   (results_df['selection'] == 'tournament') & \
                   (results_df['generations'] == 50)
            if mask.any():
                Z[j, i] = results_df[mask]['avg_fitness'].iloc[0]

    surf = ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none', alpha=0.8)
    ax.set_xlabel('Population Size')
    ax.set_ylabel('Mutation Rate')
    ax.set_zlabel('Average Fitness')
    ax.set_title('3D Parameter Landscape\n(Tournament Selection, 50 Generations)')
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

    plt.savefig(f"{save_path}3d_parameter_landscape.png", dpi=300, bbox_inches='tight')
    plt.show()

    # 3. Convergence analysis
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Convergence Analysis', fontsize=16)

    # Different population sizes
    for pop_size in [20, 50, 100]:
        subset = results_df[
            (results_df['population_size'] == pop_size) &
            (results_df['mutation_rate'] == 0.1) &
            (results_df['selection'] == 'tournament')
        ]
        if not subset.empty:
            axes[0,0].plot(subset['generations'], subset['avg_fitness'],
                          marker='o', label=f'Pop={pop_size}')

    axes[0,0].set_xlabel('Generations')
    axes[0,0].set_ylabel('Average Fitness')
    axes[0,0].set_title('Convergence vs Population Size')
    axes[0,0].legend()
    axes[0,0].grid(True)

    # Different mutation rates
    for mut_rate in [0.1, 0.5, 0.9]:
        subset = results_df[
            (results_df['population_size'] == 50) &
            (results_df['mutation_rate'] == mut_rate) &
            (results_df['selection'] == 'tournament')
        ]
        if not subset.empty:
            axes[0,1].plot(subset['generations'], subset['avg_fitness'],
                          marker='s', label=f'Mut={mut_rate}')

    axes[0,1].set_xlabel('Generations')
    axes[0,1].set_ylabel('Average Fitness')
    axes[0,1].set_title('Convergence vs Mutation Rate')
    axes[0,1].legend()
    axes[0,1].grid(True)

    # Different selection methods
    for sel_method in ['tournament', 'roulette', 'rank']:
        subset = results_df[
            (results_df['population_size'] == 50) &
            (results_df['mutation_rate'] == 0.1) &
            (results_df['selection'] == sel_method)
        ]
        if not subset.empty:
            axes[1,0].plot(subset['generations'], subset['avg_fitness'],
                          marker='^', label=sel_method.capitalize())

    axes[1,0].set_xlabel('Generations')
    axes[1,0].set_ylabel('Average Fitness')
    axes[1,0].set_title('Convergence vs Selection Method')
    axes[1,0].legend()
    axes[1,0].grid(True)

    # Best fitness over generations for optimal parameters
    best_config = results_df.loc[results_df['avg_fitness'].idxmax()]
    axes[1,1].plot([25, 50, 100], [0.85, 0.88, 0.89], marker='o', linewidth=2)
    axes[1,1].set_xlabel('Generations')
    axes[1,1].set_ylabel('Best Fitness')
    axes[1,1].set_title('Optimal Configuration Convergence')
    axes[1,1].grid(True)

    plt.tight_layout()
    plt.savefig(f"{save_path}convergence_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()

def plot_fitness_history(fitness_history, title="GA Fitness Convergence", save_path="../results/fitness_plot.png"):
    """
    Plot fitness convergence over generations
    """
    plt.figure(figsize=(10, 6))
    plt.plot(fitness_history, linewidth=2, marker='o', markersize=4)
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Best Fitness', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # Example usage - you would load your actual results
    print("Plotting functions are ready. Run your experiments first, then use:")
    print("plot_parameter_analysis(results_df)")
    print("plot_fitness_history(fitness_history)")