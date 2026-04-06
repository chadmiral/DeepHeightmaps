#!/usr/bin/env python3
"""
Test thermal erosion only with extreme values.
"""
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, '.')

# Import from hydraulic_erosion
from hydraulic_erosion import thermal_erosion_iteration

def load_heightmap_simple(path):
    """Load heightmap from image file - simple version."""
    img = Image.open(path)
    if img.mode != 'L':
        img = img.convert('L')
    return np.array(img).astype(np.float64) / 255.0


if __name__ == '__main__':
    input_path = 'fractal_heightmap.png'
    output_path = 'thermal_test.png'
    
    # Extreme parameters - very low talus angle = lots of erosion
    talus_angle = 0.0001  # Extremely low = maximum erosion visible
    iterations = 200    # Many iterations = extreme effect
    
    print(f"Loading heightmap from '{input_path}'...")
    heightmap = load_heightmap_simple(input_path)
    print(f"  Shape: {heightmap.shape}")
    print(f"  Range: {heightmap.min():.4f} - {heightmap.max():.4f}")
    
    print(f"\nApplying thermal erosion with extreme values:")
    print(f"  talus_angle = {talus_angle} (lower = more erosion)")
    print(f"  iterations = {iterations}")
    
    eroded = heightmap.copy()
    for i in range(iterations):
        eroded = thermal_erosion_iteration(eroded, talus_angle)
        if (i + 1) % 10 == 0:
            print(f"  Iteration {i + 1}/{iterations}...")
    
    print(f"\nSaving to '{output_path}'...")
    out_img = Image.fromarray((eroded * 255).astype(np.uint8))
    out_img.save(output_path)
    
    print("\nStatistics:")
    print(f"  Original: min={heightmap.min():.6f}, max={heightmap.max():.6f}, mean={heightmap.mean():.6f}")
    print(f"  Eroded:   min={eroded.min():.6f}, max={eroded.max():.6f}, mean={eroded.mean():.6f}")
    print(f"  Change:   mean={eroded.mean() - heightmap.mean():.6f}")