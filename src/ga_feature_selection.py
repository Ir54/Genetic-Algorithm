import numpy as np
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("data/dataset.csv")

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


# Selection (Tournament)
def selection(population, fitness_scores):

    tournament_size = 3
    selected = []

    for _ in range(population_size):
        participants = random.sample(list(zip(population, fitness_scores)), tournament_size)
        winner = max(participants, key=lambda x: x[1])
        selected.append(winner[0])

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

    selected = selection(population, fitness_scores)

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