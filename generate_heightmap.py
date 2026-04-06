#!/usr/bin/env python3
"""
Generate heightmap with fractal noise (multiple octaves of Perlin noise).

This creates more realistic terrain by combining multiple frequencies
of noise at different amplitudes.
"""

import numpy as np
from PIL import Image
import os


def generate_fractal_heightmap(size=256, octaves=6, persistence=0.5, lacunarity=2.0, 
                               scale=8.0, base_height=0.5, seed=None):
    """
    Generate a heightmap using fractal Brownian motion (fBm).
    
    Args:
        size: Image size (size x size)
        octaves: Number of noise octaves to combine
        persistence: How much each octave contributes (0-1)
        lacunarity: How much frequency increases per octave
        scale: Base scale of the noise (larger = smoother terrain)
        base_height: Base height value
        seed: Random seed for reproducibility
    
    Returns:
        Heightmap array (float64)
    """
    if seed is not None:
        np.random.seed(seed)
    
    def smoothstep(t):
        return t * t * (3 - 2 * t)
    
    heightmap = np.zeros((size, size), dtype=np.float64)
    amplitude = 1.0
    frequency = 1.0 / scale  # Start with lower frequency for smoother terrain
    max_val = 0.0
    
    for _ in range(octaves):
        # Random gradient field
        grad_x = np.random.randn(size + 1, size + 1) * 2 - 1
        grad_y = np.random.randn(size + 1, size + 1) * 2 - 1
        
        # Create coordinates
        x = np.linspace(0, frequency * np.pi * 2, size)
        y = np.linspace(0, frequency * np.pi * 2, size)
        xx, yy = np.meshgrid(x, y)
        
        xi = xx.astype(int) % size
        yi = yy.astype(int) % size
        xf = xx - xi.astype(float)
        yf = yy - yi.astype(float)
        
        # Smooth interpolation
        u = smoothstep(xf)
        v = smoothstep(yf)
        
        # Interpolate
        n00 = grad_x[yi, xi] * xf + grad_y[yi, xi] * yf
        n01 = grad_x[yi, xi + 1] * (xf - 1) + grad_y[yi, xi + 1] * yf
        n10 = grad_x[yi + 1, xi] * xf + grad_y[yi + 1, xi] * (yf - 1)
        n11 = grad_x[yi + 1, xi + 1] * (xf - 1) + grad_y[yi + 1, xi + 1] * (yf - 1)
        
        nx0 = n00 * (1 - u) + n01 * u
        nx1 = n10 * (1 - u) + n11 * u
        
        noise = nx0 * (1 - v) + nx1 * v
        
        heightmap += noise * amplitude
        max_val += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    
    # Normalize to [0, 1] range by scaling
    heightmap = (heightmap - heightmap.min()) / (heightmap.max() - heightmap.min() + 1e-10)
    
    # Apply base_height
    heightmap = heightmap * (1 - base_height) + base_height
    
    # Ensure still in [0,1] by scaling
    heightmap = (heightmap - heightmap.min()) / (heightmap.max() - heightmap.min() + 1e-10)
    
    return heightmap


def generate_perlin_heightmap_fast(size=256, octaves=6, seed=42):
    """
    Faster Perlin noise generation using gradient grid method.
    """
    np.random.seed(seed)
    
    # Create smooth interpolation function
    def smoothstep(t):
        return t * t * (3 - 2 * t)
    
    heightmap = np.zeros((size, size), dtype=np.float64)
    amplitude = 1.0
    frequency = 1
    scale = size / 4
    max_val = 0.0
    
    for _ in range(octaves):
        # Random gradient field
        grad_x = np.random.randn(size + 1, size + 1) * 2 - 1
        grad_y = np.random.randn(size + 1, size + 1) * 2 - 1
        
        # Create coordinates
        x = np.linspace(0, frequency * np.pi * 2, size)
        y = np.linspace(0, frequency * np.pi * 2, size)
        xx, yy = np.meshgrid(x, y)
        
        xi = xx.astype(int) % size
        yi = yy.astype(int) % size
        xf = xx - xi.astype(float)
        yf = yy - yi.astype(float)
        
        # Smooth interpolation
        u = smoothstep(xf)
        v = smoothstep(yf)
        
        # Interpolate
        n00 = grad_x[yi, xi] * xf + grad_y[yi, xi] * yf
        n01 = grad_x[yi, xi + 1] * (xf - 1) + grad_y[yi, xi + 1] * yf
        n10 = grad_x[yi + 1, xi] * xf + grad_y[yi + 1, xi] * (yf - 1)
        n11 = grad_x[yi + 1, xi + 1] * (xf - 1) + grad_y[yi + 1, xi + 1] * (yf - 1)
        
        nx0 = n00 * (1 - u) + n01 * u
        nx1 = n10 * (1 - u) + n11 * u
        
        noise = nx0 * (1 - v) + nx1 * v
        
        heightmap += noise * amplitude
        max_val += amplitude
        amplitude *= 0.5
        frequency *= 2
    
    # Normalize
    heightmap = (heightmap / max_val + 1) / 2
    return heightmap


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate fractal heightmap')
    parser.add_argument('--size', type=int, default=256, help='Image size')
    parser.add_argument('--octaves', type=int, default=6, help='Number of octaves')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output', default='/Users/chad/deepHeightMaps/fractal_heightmap.png')
    args = parser.parse_args()
    
    print(f"Generating heightmap {args.size}x{args.size} with {args.octaves} octaves...")
    heightmap = generate_perlin_heightmap_fast(args.size, args.octaves, args.seed)
    
    print(f"  Range: {heightmap.min():.4f} - {heightmap.max():.4f}")
    print(f"  Mean: {heightmap.mean():.4f}")
    
    # Save as grayscale image
    img = Image.fromarray((heightmap * 255).astype(np.uint8))
    img.save(args.output)
    print(f"Saved to {args.output}")