import numpy as np
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("data/dataset.csv")

# Handle missing values (replace '?' with NaN and drop rows with missing values)
data = data.replace('?', np.nan)
data = data.dropna()

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

n_features = X.shape[1]

# GA parameters
population_size = 50
mutation_rate = 0.1
generations = 50
selection_method = "tournament"  # Options: "tournament", "roulette", "rank"

# Initialize population
def initialize_population():
    population = []
    for _ in range(population_size):
        chromosome = np.random.randint(0, 2, n_features)
        population.append(chromosome)
    return population

# Fitness function
def fitness(chromosome):

    if np.sum(chromosome) == 0:
        return 0

    selected_features = X_train.iloc[:, chromosome == 1]

    model = RandomForestClassifier()
    model.fit(selected_features, y_train)

    test_features = X_test.iloc[:, chromosome == 1]
    predictions = model.predict(test_features)

    accuracy = accuracy_score(y_test, predictions)

    feature_ratio = np.sum(chromosome) / n_features

    fitness_value = 0.9 * accuracy + 0.1 * (1 - feature_ratio)

    return fitness_value


# Selection
def selection(population, fitness_scores, method="tournament"):
    if method == "tournament":
        return selection_tournament(population, fitness_scores)
    elif method == "roulette":
        return selection_roulette(population, fitness_scores)
    elif method == "rank":
        return selection_rank(population, fitness_scores)
    else:
        raise ValueError("Invalid selection method")

def selection_tournament(population, fitness_scores):
    tournament_size = 3
    selected = []
    for _ in range(population_size):
        participants = random.sample(list(zip(population, fitness_scores)), tournament_size)
        winner = max(participants, key=lambda x: x[1])
        selected.append(winner[0])
    return selected

def selection_roulette(population, fitness_scores):
    selected = []
    total_fitness = sum(fitness_scores)
    if total_fitness == 0:
        return random.choices(population, k=population_size)

    for _ in range(population_size):
        pick = random.uniform(0, total_fitness)
        current_sum = 0
        for i, fitness in enumerate(fitness_scores):
            current_sum += fitness
            if current_sum >= pick:
                selected.append(population[i])
                break
    return selected

def selection_rank(population, fitness_scores):
    # Sort by fitness (higher fitness = higher rank)
    sorted_indices = np.argsort(fitness_scores)[::-1]  # Descending order
    ranks = np.arange(1, len(fitness_scores) + 1)[::-1]  # Higher rank for better fitness

    selected = []
    total_rank = sum(ranks)

    for _ in range(population_size):
        pick = random.uniform(0, total_rank)
        current_sum = 0
        for i, rank in enumerate(ranks):
            current_sum += rank
            if current_sum >= pick:
                selected.append(population[sorted_indices[i]])
                break
    return selected


# Crossover
def crossover(parent1, parent2):

    point = random.randint(1, n_features - 1)

    child1 = np.concatenate((parent1[:point], parent2[point:]))
    child2 = np.concatenate((parent2[:point], parent1[point:]))

    return child1, child2


# Mutation
def mutate(chromosome):

    for i in range(len(chromosome)):
        if random.random() < mutation_rate:
            chromosome[i] = 1 - chromosome[i]

    return chromosome


# GA main loop
population = initialize_population()

best_fitness_history = []

for generation in range(generations):

    fitness_scores = [fitness(ch) for ch in population]

    best_fitness = max(fitness_scores)
    best_fitness_history.append(best_fitness)

    print("Generation:", generation, "Best Fitness:", best_fitness)

    selected = selection(population, fitness_scores, selection_method)

    next_population = []

    for i in range(0, population_size, 2):

        parent1 = selected[i]
        parent2 = selected[i + 1]

        child1, child2 = crossover(parent1, parent2)

        child1 = mutate(child1)
        child2 = mutate(child2)

        next_population.extend([child1, child2])

    population = next_population


# Final result
fitness_scores = [fitness(ch) for ch in population]

best_index = np.argmax(fitness_scores)
best_chromosome = population[best_index]

print("\nBest Chromosome:", best_chromosome)
print("Selected Features:", np.sum(best_chromosome))
print("Best Fitness:", fitness_scores[best_index])

# Experiment function for parameter analysis
def run_experiment(pop_size, mut_rate, n_generations, sel_method, n_runs=3):
    """Run GA with specific parameters multiple times and return average results"""
    results = []

    for run in range(n_runs):
        print(f"Run {run+1}/{n_runs} - Pop: {pop_size}, Mut: {mut_rate}, Gen: {n_generations}, Sel: {sel_method}")

        # Temporarily modify global parameters
        global population_size, mutation_rate, generations, selection_method
        old_pop, old_mut, old_gen, old_sel = population_size, mutation_rate, generations, selection_method

        population_size, mutation_rate, generations, selection_method = pop_size, mut_rate, n_generations, sel_method

        # Run GA
        population = initialize_population()
        best_fitness_history = []

        for generation in range(generations):
            fitness_scores = [fitness(ch) for ch in population]
            best_fitness = max(fitness_scores)
            best_fitness_history.append(best_fitness)

            selected = selection(population, fitness_scores, selection_method)
            next_population = []

            for i in range(0, population_size, 2):
                parent1 = selected[i]
                parent2 = selected[i + 1] if i + 1 < len(selected) else selected[0]

                child1, child2 = crossover(parent1, parent2)
                child1 = mutate(child1)
                child2 = mutate(child2)
                next_population.extend([child1, child2])

            population = next_population[:population_size]  # Ensure correct population size

        # Get final results
        fitness_scores = [fitness(ch) for ch in population]
        best_index = np.argmax(fitness_scores)
        best_chromosome = population[best_index]
        final_fitness = fitness_scores[best_index]
        n_selected_features = np.sum(best_chromosome)

        results.append({
            'run': run + 1,
            'best_fitness': final_fitness,
            'selected_features': n_selected_features,
            'chromosome': best_chromosome.copy(),
            'fitness_history': best_fitness_history.copy()
        })

        # Restore original parameters
        population_size, mutation_rate, generations, selection_method = old_pop, old_mut, old_gen, old_sel

    # Calculate averages
    avg_fitness = np.mean([r['best_fitness'] for r in results])
    avg_features = np.mean([r['selected_features'] for r in results])
    std_fitness = np.std([r['best_fitness'] for r in results])

    return {
        'params': {'pop_size': pop_size, 'mut_rate': mut_rate, 'generations': n_generations, 'selection': sel_method},
        'avg_fitness': avg_fitness,
        'avg_features': avg_features,
        'std_fitness': std_fitness,
        'runs': results
    }


# Run all experiments
if __name__ == "__main__":
    # Parameter combinations
    population_sizes = [20, 50, 100]
    mutation_rates = [0.1, 0.5, 0.9]
    generation_options = [25, 50, 100]  # Low, Medium, High
    selection_methods = ["tournament", "roulette", "rank"]

    all_results = []

    print("Starting GA Parameter Experiments...")
    print("=" * 50)

    for pop_size in population_sizes:
        for mut_rate in mutation_rates:
            for n_gen in generation_options:
                for sel_method in selection_methods:
                    result = run_experiment(pop_size, mut_rate, n_gen, sel_method)
                    all_results.append(result)

                    print(f"Completed: Pop{pop_size}_Mut{mut_rate}_Gen{n_gen}_{sel_method}")
                    print(".4f")
                    print(f"  Selected Features: {result['avg_features']:.1f}")
                    print("-" * 30)

    # Find best configuration
    best_result = max(all_results, key=lambda x: x['avg_fitness'])
    print("\n" + "=" * 50)
    print("BEST CONFIGURATION:")
    print(f"Parameters: {best_result['params']}")
    print(".4f")
    print(f"Selected Features: {best_result['avg_features']:.1f}")
    print("=" * 50)