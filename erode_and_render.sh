#!/bin/bash
# Auto-generated script to run hydraulic erosion and render
# Generated at: 2026-04-03 12:27:24

# Run erosion
python3 "/Users/chad/deepHeightMaps/hydraulic_erosion.py" \
    "fractal_heightmap.png" \
    "eroded_full.png" \
    --particles 1000 \
    --iterations 100 \
    --dt 0.5 \
    --inertia 0.015 \
    --sediment_capacity 0.2 \
    --deposition_rate 0.3 \
    --erosion_rate 1.0 \
    --evaporation 0.02 \
    --min_slope 0.01 \
    --seed 42 \
    --thermal_iterations 10 \
    --talus_angle 0.5

# Render the eroded heightmap
python3 "/Users/chad/deepHeightMaps/render_heightmap_blender.py" \
    "eroded_full.png" \
    "eroded_full_render.png"

echo "Done! Rendered image: eroded_full_render.png"
