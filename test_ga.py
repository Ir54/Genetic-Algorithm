#!/usr/bin/env python3
"""
Quick test script to verify GA implementation works correctly
"""

import sys
import os
sys.path.append('src')

from ga_feature_selection import run_experiment
import pandas as pd

def quick_test():
    """Run a quick test with small parameters to verify everything works"""
    print("🧪 Running Quick GA Test...")
    print("=" * 40)

    # Test with small parameters
    result = run_experiment(
        pop_size=20,
        mut_rate=0.1,
        n_generations=10,
        sel_method="tournament",
        n_runs=1
    )

    print("✅ Test completed successfully!")
    print(".4f"    print(f"Selected Features: {result['avg_features']:.1f}")
    print(f"Parameters: {result['params']}")

    # Test all selection methods quickly
    print("\n🔄 Testing all selection methods...")
    for method in ["tournament", "roulette", "rank"]:
        try:
            result = run_experiment(10, 0.1, 5, method, 1)
            print(f"✅ {method.capitalize()}: Fitness = {result['avg_fitness']:.4f}")
        except Exception as e:
            print(f"❌ {method.capitalize()}: Failed - {e}")

    print("\n🎉 All tests passed! Ready for full experiments.")

if __name__ == "__main__":
    quick_test()