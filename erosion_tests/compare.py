#!/usr/bin/env python3
"""
Compare output images to see if erosion is visible.
"""

import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, '/Users/chad/deepHeightMaps')
from hydraulic_erosion import load_heightmap

test_dir = '/Users/chad/deepHeightMaps/erosion_tests'

# Load original and eroded
orig, _, _ = load_heightmap('/Users/chad/deepHeightMaps/perlin_heightmap.png')
eroded, _, _ = load_heightmap(f'{test_dir}/test_v2.png')

print("Original:")
print(f"  min={orig.min():.6f}, max={orig.max():.6f}, mean={orig.mean():.6f}")

print("\nEroded:")
print(f"  min={eroded.min():.6f}, max={eroded.max():.6f}, mean={eroded.mean():.6f}")

diff = eroded - orig

print("\nDifference:")
print(f"  min={diff.min():.6f}, max={diff.max():.6f}, mean={diff.mean():.6f}")
print(f"  std={diff.std():.6f}")
print(f"  abs sum={np.abs(diff).sum():.6f}")

# Count pixels with significant change
eroded_pixels = (diff < -0.01).sum()
deposited_pixels = (diff > 0.01).sum()

print(f"\nPixels eroded (>0.01 decrease): {eroded_pixels}")
print(f"Pixels deposited (>0.01 increase): {deposited_pixels}")

# Show some specific differences
print("\nSample differences:")
for y in range(0, 256, 32):
    for x in range(0, 256, 32):
        d = diff[y, x]
        if abs(d) > 0.05:
            print(f"  ({x},{y}): orig={orig[y,x]:.4f}, eroded={eroded[y,x]:.4f}, diff={d:.4f}")