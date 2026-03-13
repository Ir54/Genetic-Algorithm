import matplotlib.pyplot as plt

plt.plot(best_fitness_history)
plt.xlabel("Generations")
plt.ylabel("Best Fitness")
plt.title("GA Convergence")
plt.savefig("../results/fitness_plot.png")
plt.show()