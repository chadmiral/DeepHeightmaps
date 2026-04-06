#!/usr/bin/env python3
"""
Detailed test to verify erosion behavior.
"""

import os
import sys
import numpy as np

sys.path.insert(0, '/Users/chad/deepHeightMaps')
from hydraulic_erosion import load_heightmap

# Load original
h, _, _ = load_heightmap('/Users/chad/deepHeightMaps/perlin_heightmap.png')
print(f"Original: {h.shape}")
print(f"  min={h.min():.6f}, max={h.max():.6f}, mean={h.mean():.6f}")
print(f"  std={h.std():.6f}")

# Check height distribution
print("\nHeight distribution:")
for threshold in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    count = (h > threshold).sum()
    print(f"  > {threshold}: {count} pixels ({100*count/(256*256):.1f}%)")

# Look at some specific heights
print("\nSample heights:")
print(f"  h[100,100] = {h[100,100]:.6f}")
print(f"  h[128,128] = {h[128,128]:.6f}")
print(f"  h[200,200] = {h[200,200]:.6f}")

# Gradient at some points (to see if there's slope)
def get_gradient(h, x, y):
    if x < 1 or x >= h.shape[1]-1 or y < 1 or y >= h.shape[0]-1:
        return 0, 0
    grad_x = (h[y, x+1] - h[y, x-1]) / 2
    grad_y = (h[y+1, x] - h[y-1, x]) / 2
    return grad_x, grad_y

print("\nGradients at sample points:")
for x, y in [(100, 100), (128, 128), (200, 200), (50, 50), (200, 50)]:
    gx, gy = get_gradient(h, x, y)
    slope = np.sqrt(gx**2 + gy**2)
    print(f"  ({x},{y}): grad_x={gx:.6f}, grad_y={gy:.6f}, slope={slope:.6f}")