# Feature Selection using Genetic Algorithm (GA)

**Programming Assignment: GA-based Feature Selection**

This project implements a comprehensive Genetic Algorithm for feature selection and analyzes the impact of various GA parameters on classification performance.

## 🎯 Assignment Objective

Use Genetic Algorithm to select optimal feature subsets for machine learning classification, analyzing how GA parameters affect:
- Classification accuracy
- Feature reduction
- Algorithm convergence

## 📋 Requirements

- **Dataset**: Use a dataset with 100+ features from UCI ML Repository
- **GA Parameters to Test**:
  - Population Size: 20, 50, 100
  - Mutation Rate: 0.1, 0.5, 0.9
  - Generations: Low (25), Medium (50), High (100)
  - Selection Methods: Roulette Wheel, Tournament, Rank
- **Deliverables**: Source code, experimental results, analysis report

## 🚀 Quick Start

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Download Dataset (with 100+ features)
```bash
python download_dataset.py
```
This will download datasets like:
- **Isolet** (617 features) - Speech recognition
- **HAR** (561 features) - Human activity recognition
- **MNIST** (784 features) - Handwritten digits

### 3. Run Parameter Experiments
```bash
python run_experiments.py
```
This will run all 81 parameter combinations (3×3×3×3) with 3 runs each, taking ~30-60 minutes.

### 4. Generate Analysis Plots
```bash
python analysis_plots.py
```

### 5. View Results
- `results/experiment_results.csv` - Summary of all experiments
- `results/detailed_results.json` - Detailed run data
- `results/*.png` - Analysis plots

## 📊 GA Implementation Details

### Chromosome Representation
- Binary string where 1 = feature selected, 0 = feature not selected
- Length equals number of features in dataset

### Fitness Function
```
Fitness = 0.9 × Classification_Accuracy + 0.1 × (1 - Feature_Ratio)
```
Where Feature_Ratio = selected_features / total_features

### Selection Methods
- **Tournament**: Select best from random subset
- **Roulette Wheel**: Probability proportional to fitness
- **Rank**: Selection based on fitness ranking

## 📈 Expected Results Analysis

### Key Findings to Report:
1. **Optimal Parameters**: Which combination gives best accuracy?
2. **Parameter Impact**:
   - How population size affects convergence?
   - Mutation rate sweet spot?
   - Selection method effectiveness?
3. **Trade-offs**: Accuracy vs feature reduction
4. **Convergence Analysis**: How quickly different configs converge?

### Sample Analysis Questions:
- Does larger population always give better results?
- Is higher mutation rate better for exploration?
- Which selection method is most robust?
- How many generations are sufficient?

## 📋 Report Structure

1. **Introduction**: Problem statement and objectives
2. **GA Design**: Chromosome representation, fitness function, operators
3. **Dataset Description**: Features, classes, preprocessing
4. **Experimental Setup**: Parameter combinations tested
5. **Results**:
   - Tables: Parameter combinations vs performance
   - Plots: Convergence curves, parameter heatmaps
   - Statistical analysis
6. **Analysis**: Parameter impact discussion
7. **Conclusions**: Optimal configuration and insights

## 🛠️ Code Structure

```
├── src/
│   └── ga_feature_selection.py    # Main GA implementation
├── download_dataset.py            # Dataset download script
├── run_experiments.py            # Experiment runner
├── analysis_plots.py             # Plotting and analysis
├── plot.py                       # Simple fitness plot
├── requirements.txt              # Dependencies
└── data/                         # Datasets
    ├── dataset.csv              # Current small dataset
    └── [large_dataset].csv      # Downloaded large dataset
```

## 🎯 What You Need to Do

1. **Get Large Dataset**: Run `download_dataset.py` to get 100+ features
2. **Modify GA Code**: Update dataset loading in `ga_feature_selection.py`
3. **Run Experiments**: Execute `run_experiments.py` (may take time)
4. **Analyze Results**: Use generated CSV/JSON and plots
5. **Write Report**: Document findings, include tables/plots
6. **Tune Parameters**: Experiment with fitness function weights if needed

## 📊 Sample Results Format

| Population | Mutation | Generations | Selection | Avg Fitness | Selected Features |
|------------|----------|-------------|-----------|-------------|-------------------|
| 50        | 0.1     | 50         | tournament| 0.876      | 23.4             |

## 🔧 Customization

- **Fitness Function**: Adjust weights in `fitness()` function
- **Dataset**: Change dataset in `download_dataset.py`
- **Parameters**: Modify ranges in `run_experiments.py`
- **Runs per Experiment**: Change `n_runs` parameter

## 📈 Performance Tips

- Start with smaller datasets for testing
- Use 3 runs per experiment for statistical significance
- Monitor memory usage with large datasets
- Consider parallel execution for faster experiments

---

**Note**: This implementation provides a complete framework for your assignment. Focus on analysis and reporting rather than just running the code.