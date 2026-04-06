#!/usr/bin/env python3
"""
Debug and test script for hydraulic erosion.

Runs a series of tests with different parameters to verify:
1. Particles are moving
2. Sediment is being picked up (erosion)
3. Sediment is being deposited
"""

import os
import sys
import numpy as np
from PIL import Image
import time

# Add parent directory to path
sys.path.insert(0, '/Users/chad/deepHeightMaps')

from hydraulic_erosion import load_heightmap, save_heightmap, simulate_vectorized


def create_test_heightmap(size=256, mode='peaks'):
    """Create test heightmap with known features."""
    x = np.linspace(0, 4 * np.pi, size)
    y = np.linspace(0, 4 * np.pi, size)
    xx, yy = np.meshgrid(x, y)
    
    if mode == 'peaks':
        # Multiple peaks - good for erosion testing
        h = np.sin(xx) * np.sin(yy) * 0.5 + 0.5
        # Add some noise
        h += np.random.rand(size, size) * 0.05
    elif mode == 'slope':
        # Simple slope going down
        h = np.linspace(1.0, 0.0, size).reshape(-1, 1) * np.ones((1, size))
    elif mode == 'valley':
        # Valley in middle
        h = np.abs(xx - xx.mean()) + np.abs(yy - yy.mean())
        h = h / h.max()
    elif mode == 'cones':
        # Multiple cones/peaks
        h = np.zeros((size, size))
        for cx, cy, r in [(64, 64, 40), (192, 192, 50), (64, 192, 30), (192, 64, 35)]:
            for y in range(size):
                for x in range(size):
                    d = np.sqrt((x - cx)**2 + (y - cy)**2)
                    h[y, x] = max(h[y, x], max(0, 1 - d/r))
    
    return h.astype(np.float64)


def run_visual_test(params, description, heightmap):
    """Run a test and return statistics."""
    print(f"\n{'='*60}")
    print(f"Test: {description}")
    print(f"Parameters: {params}")
    print(f"{'='*60}")
    
    # Track heightmap stats before
    h_before = heightmap.copy()
    stats_before = {
        'min': h_before.min(),
        'max': h_before.max(),
        'mean': h_before.mean(),
        'std': h_before.std()
    }
    
    # Run simulation
    start = time.time()
    eroded = simulate_vectorized(heightmap.copy(), params.get('num_particles', 1000), params)
    elapsed = time.time() - start
    
    # Stats after
    stats_after = {
        'min': eroded.min(),
        'max': eroded.max(),
        'mean': eroded.mean(),
        'std': eroded.std()
    }
    
    # Calculate changes
    diff = eroded - h_before
    eroded_amt = np.abs(diff).sum()
    positive = (diff > 0.0001).sum()  # Pixels that increased (deposition)
    negative = (diff < -0.0001).sum()  # Pixels that decreased (erosion)
    
    print(f"  Before: min={stats_before['min']:.4f}, max={stats_before['max']:.4f}, mean={stats_before['mean']:.4f}")
    print(f"  After:  min={stats_after['min']:.4f}, max={stats_after['max']:.4f}, mean={stats_after['mean']:.4f}")
    print(f"  Change: mean={stats_after['mean'] - stats_before['mean']:.6f}")
    print(f"  Erosion pixels: {negative}")
    print(f"  Deposition pixels: {positive}")
    print(f"  Total change: {eroded_amt:.6f}")
    print(f"  Time: {elapsed:.2f}s")
    
    return {
        'description': description,
        'params': params,
        'before': stats_before,
        'after': stats_after,
        'eroded_pixels': negative,
        'deposited_pixels': positive,
        'total_change': eroded_amt,
        'time': elapsed,
        'eroded_heightmap': eroded
    }


def main():
    test_dir = '/Users/chad/deepHeightMaps/erosion_tests'
    os.makedirs(test_dir, exist_ok=True)
    
    # Create test heightmap
    print("Creating test heightmap...")
    h = create_test_heightmap(256, 'peaks')
    
    # Save original
    orig_path = os.path.join(test_dir, 'test_original.png')
    save_heightmap(orig_path, h, {}, 'pil')
    print(f"Saved original to {orig_path}")
    
    results = []
    
    # Test 1: Very basic parameters - just verify particles move
    params1 = {
        'inertia': 0.1,
        'erosion_rate': 1.0,  # Max erosion
        'deposition_rate': 1.0,  # Max deposition
        'sediment_capacity': 0.001,  # Very low capacity = lots of erosion
        'evaporation': 0.1,  # Fast evaporation (short lifetime)
        'min_slope': 0.001,
        'seed': 42,
        'dt': 1.0  # Full timestep
    }
    r = run_visual_test(params1, "High erosion, fast evaporation", h)
    results.append(r)
    save_heightmap(os.path.join(test_dir, 'test1_high_erosion.png'), r['eroded_heightmap'], {}, 'pil')
    
    # Test 2: Very low inertia - particles should follow gradient closely
    params2 = {
        'inertia': 0.0,  # Follow gradient exactly
        'erosion_rate': 0.5,
        'deposition_rate': 0.5,
        'sediment_capacity': 0.01,
        'evaporation': 0.05,
        'min_slope': 0.001,
        'seed': 42,
        'dt': 0.1
    }
    r = run_visual_test(params2, "Zero inertia, follows gradient", h)
    results.append(r)
    save_heightmap(os.path.join(test_dir, 'test2_zero_inertia.png'), r['eroded_heightmap'], {}, 'pil')
    
    # Test 3: Long lifetime (low evaporation)
    params3 = {
        'inertia': 0.05,
        'erosion_rate': 0.5,
        'deposition_rate': 0.5,
        'sediment_capacity': 0.01,
        'evaporation': 0.001,  # Very slow evaporation = long lifetime
        'min_slope': 0.001,
        'seed': 42,
        'dt': 0.1
    }
    r = run_visual_test(params3, "Long particle lifetime", h)
    results.append(r)
    save_heightmap(os.path.join(test_dir, 'test3_long_lifetime.png'), r['eroded_heightmap'], {}, 'pil')
    
    # Test 4: High sediment capacity (particles carry more, less deposition)
    params4 = {
        'inertia': 0.05,
        'erosion_rate': 0.3,
        'deposition_rate': 0.3,
        'sediment_capacity': 1.0,  # High capacity = carry more sediment
        'evaporation': 0.02,
        'min_slope': 0.001,
        'seed': 42,
        'dt': 0.02
    }
    r = run_visual_test(params4, "High sediment capacity", h)
    results.append(r)
    save_heightmap(os.path.join(test_dir, 'test4_high_capacity.png'), r['eroded_heightmap'], {}, 'pil')
    
    # Test 5: Low capacity (particles deposit frequently)
    params5 = {
        'inertia': 0.05,
        'erosion_rate': 0.3,
        'deposition_rate': 0.9,  # High deposition
        'sediment_capacity': 0.0001,  # Very low capacity = deposit immediately
        'evaporation': 0.02,
        'min_slope': 0.001,
        'seed': 42,
        'dt': 0.02
    }
    r = run_visual_test(params5, "Low sediment capacity", h)
    results.append(r)
    save_heightmap(os.path.join(test_dir, 'test5_low_capacity.png'), r['eroded_heightmap'], {}, 'pil')
    
    # Test 6: Many particles with default-ish params
    params6 = {
        'inertia': 0.05,
        'erosion_rate': 0.5,
        'deposition_rate': 0.5,
        'sediment_capacity': 0.05,
        'evaporation': 0.01,
        'min_slope': 0.01,
        'seed': 42,
        'dt': 0.1
    }
    r = run_visual_test(params6, "Default-like params", h)
    results.append(r)
    save_heightmap(os.path.join(test_dir, 'test6_default.png'), r['eroded_heightmap'], {}, 'pil')
    
    # Test 7: Extreme parameters - very aggressive
    params7 = {
        'inertia': 0.0,
        'erosion_rate': 1.0,
        'deposition_rate': 1.0,
        'sediment_capacity': 0.001,  # Very low capacity
        'evaporation': 0.001,  # Very slow evaporation
        'min_slope': 0.0001,
        'seed': 42,
        'dt': 1.0
    }
    r = run_visual_test(params7, "Extreme: max erosion/deposition", h)
    results.append(r)
    save_heightmap(os.path.join(test_dir, 'test7_extreme.png'), r['eroded_heightmap'], {}, 'pil')
    
    # Test 8: Slope test
    print("\n\n" + "="*60)
    print("SLOPE TEST")
    print("="*60)
    h_slope = create_test_heightmap(256, 'slope')
    save_heightmap(os.path.join(test_dir, 'test_slope_orig.png'), h_slope, {}, 'pil')
    
    params8 = {
        'inertia': 0.05,
        'erosion_rate': 0.5,
        'deposition_rate': 0.5,
        'sediment_capacity': 0.01,
        'evaporation': 0.02,
        'min_slope': 0.001,
        'seed': 42,
        'dt': 0.1
    }
    r = run_visual_test(params8, "Slope test", h_slope)
    results.append(r)
    save_heightmap(os.path.join(test_dir, 'test8_slope.png'), r['eroded_heightmap'], {}, 'pil')
    
    # Summary
    print("\n\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    for i, res in enumerate(results):
        print(f"\nTest {i+1}: {res['description']}")
        print(f"  Eroded pixels: {res['eroded_pixels']}")
        print(f"  Deposited pixels: {res['deposited_pixels']}")
        print(f"  Total change: {res['total_change']:.6f}")
        
        if res['eroded_pixels'] == 0 and res['deposited_pixels'] == 0:
            print("  ⚠️  WARNING: No erosion or deposition detected!")
        elif res['total_change'] < 0.001:
            print("  ⚠️  WARNING: Very small total change!")
        else:
            print("  ✓ Particles appear to be working")


if __name__ == '__main__':
    main()