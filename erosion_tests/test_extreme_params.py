#!/usr/bin/env python3
"""
Direct test script for erosion with extreme parameters.
"""

import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, '/Users/chad/deepHeightMaps')
from hydraulic_erosion import load_heightmap, save_heightmap, simulate_vectorized

# Load original
print("Loading heightmap...")
h, _, _ = load_heightmap('/Users/chad/deepHeightMaps/perlin_heightmap.png')
print(f"Loaded: {h.shape}, min={h.min():.4f}, max={h.max():.4f}, mean={h.mean():.4f}")

# Very aggressive erosion parameters
params = {
    'inertia': 0.0,
    'erosion_rate': 1.0,  # Full erosion
    'deposition_rate': 1.0,  # Full deposition  
    'sediment_capacity': 0.001,  # Very low capacity
    'evaporation': 0.001,  # Slow evaporation
    'min_slope': 0.0001,
    'seed': 42,
    'dt': 1.0
}

print("\nRunning with extreme parameters...")
print(f"Params: {params}")

result = simulate_vectorized(h.copy(), 50000, params)

print(f"\nResult: min={result.min():.4f}, max={result.max():.4f}, mean={result.mean():.4f}")

diff = result - h
print(f"Diff: min={diff.min():.4f}, max={diff.max():.4f}, sum={np.abs(diff).sum():.4f}")
print(f"Eroded pixels: {(diff < -0.001).sum()}")
print(f"Deposited pixels: {(diff > 0.001).sum()}")

save_heightmap('/Users/chad/deepHeightMaps/erosion_tests/test_extreme.png', result, {}, 'pil')