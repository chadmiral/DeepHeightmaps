#!/usr/bin/env python3
"""
Hydraulic Erosion Simulator for Heightmap Terrain

A GPU-accelerated hydraulic erosion simulator that processes heightmap raster images.
Supports various image formats including GeoTIFF, and handles any bit depth (8, 16, 32-bit, floating point).

Usage:
    python hydraulic_erosion.py input.png output.png
    python hydraulic_erosion.py terrain.tif eroded.tif --particles 50000 --erosion_rate 0.3
    python hydraulic_erosion.py input.png output.png --no-gpu --particles 10000

Features:
    - GPU acceleration via OpenCL (if available)
    - SIMD CPU acceleration via Numba
    - Fully vectorized NumPy fallback
    - Supports GeoTIFF and standard image formats
    - Handles 8/16/32-bit and floating point heightmaps
    - Configurable erosion parameters via CLI
"""

import os
import sys
import argparse
import time
import numpy as np
from PIL import Image

# Try to import optional dependencies
try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

try:
    import pyopencl as cl
    HAS_OPENCL = True
except ImportError:
    HAS_OPENCL = False

try:
    import torch
    HAS_TORCH = True
    HAS_MPS = torch.backends.mps.is_available()
except ImportError:
    HAS_TORCH = False
    HAS_MPS = False


# ============================================================================
# Image Loading/Saving
# ============================================================================

def load_heightmap(filename):
    """
    Load heightmap from file, supporting various formats.
    
    Handles:
    - GeoTIFF (.tif, .tiff) via rasterio
    - Standard images (PNG, JPEG, etc.) via PIL
    
    Args:
        filename: Path to input heightmap
        
    Returns:
        tuple: (heightmap_array, metadata_dict, mode)
    """
    ext = os.path.splitext(filename)[1].lower()
    
    if ext in ['.tif', '.tiff', '.geotiff', '.gtiff']:
        if HAS_RASTERIO:
            with rasterio.open(filename) as src:
                data = src.read(1)
                profile = src.profile.copy()
                
                # Normalize based on dtype
                if data.dtype == np.uint16:
                    data = data.astype(np.float64) / 65535.0
                elif data.dtype == np.uint8:
                    data = data.astype(np.float64) / 255.0
                elif data.dtype == np.float32:
                    data = data.astype(np.float64)
                elif data.dtype == np.float64:
                    pass  # Already float64
                else:
                    data = data.astype(np.float64)
                
                return data, profile, 'rasterio'
        else:
            # Fallback to PIL for basic TIFF
            img = Image.open(filename)
            data = np.array(img, dtype=np.float64)
            if data.max() > 1.0:
                data = data / 255.0
            return data, {}, 'pil'
    else:
        # Use PIL for standard image formats
        img = Image.open(filename)
        data = np.array(img, dtype=np.float64)
        
        # Handle RGB/RGBA by converting to grayscale
        if len(data.shape) == 3:
            data = np.mean(data, axis=2)
        
        # Normalize to 0-1 range
        if data.max() > 1.0:
            data = data / 255.0
        
        return data, {}, 'pil'


def save_heightmap(filename, heightmap, profile, mode):
    """
    Save heightmap to file, preserving format when possible.
    
    Args:
        filename: Output path
        heightmap: Heightmap array (0-1 normalized)
        profile: Metadata from original file
        mode: Loading mode ('rasterio' or 'pil')
    """
    ext = os.path.splitext(filename)[1].lower()
    
    # Normalize to 0-1 range
    data = np.clip(heightmap, 0, 1)
    
    if ext in ['.tif', '.tiff'] and mode == 'rasterio' and HAS_RASTERIO:
        # Save as GeoTIFF with original metadata
        if 'dtype' in profile:
            if profile['dtype'] == np.uint16:
                out_data = (data * 65535).astype(np.uint16)
            elif profile['dtype'] == np.float32:
                out_data = data.astype(np.float32)
            elif profile['dtype'] == np.float64:
                out_data = data
            else:
                out_data = data
        else:
            out_data = data
        
        profile.update({
            'count': 1,
            'dtype': out_data.dtype
        })
        with rasterio.open(filename, 'w', **profile) as dst:
            dst.write(out_data, 1)
    else:
        # Save as standard image (PNG by default)
        out_data = (data * 255).astype(np.uint8)
        img = Image.fromarray(out_data, mode='L')
        img.save(filename)


# ============================================================================
# GPU/OpenCL Implementation
# ============================================================================

class OpenCLErosion:
    """OpenCL-based hydraulic erosion simulator."""
    
    KERNEL_SRC = """
    // Xorshift random number generator
    uint xorshift(uint state) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    
    // Generate random float in [0,1] from state - uses private pointer
    double rand_uniform(__private uint *rng_state) {
        *rng_state = xorshift(*rng_state);
        return (double)(*rng_state) / (double)UINT_MAX;
    }
    
    __kernel void erode(
        __global double *heightmap,
        const int width,
        const int height,
        const double inertia,
        const double erosion_rate,
        const double deposition_rate,
        const double sediment_capacity,
        const double evaporation,
        const double min_slope,
        const double dt,
        const int num_particles,
        const uint seed
    )
    {
        int gid = get_global_id(0);
        if (gid >= num_particles) return;
        
        // Initialize RNG state
        uint rng_state = seed + gid * 79717;
        
        // Random start position
        int x = (int)(rand_uniform(&rng_state) * (width - 2)) + 1;
        int y = (int)(rand_uniform(&rng_state) * (height - 2)) + 1;
        
        double water = 1.0;
        double sediment = 0.0;
        double dir_x = 0.0;
        double dir_y = 0.0;
        
        for (int step = 0; step < 100 && water > 0.001; step++) {
            int idx = y * width + x;
            
            // Calculate gradient
            double grad_x = 0.0;
            double grad_y = 0.0;
            
            if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
                grad_x = (heightmap[y * width + (x + 1)] - heightmap[y * width + (x - 1)]) / 2.0;
                grad_y = (heightmap[(y + 1) * width + x] - heightmap[(y - 1) * width + x]) / 2.0;
            }
            
            // Update direction
            dir_x = dir_x * inertia - grad_x * (1.0 - inertia);
            dir_y = dir_y * inertia - grad_y * (1.0 - inertia);
            
            // Normalize
            double dir_len = sqrt(dir_x * dir_x + dir_y * dir_y);
            if (dir_len > 0.0001) {
                dir_x /= dir_len;
                dir_y /= dir_len;
            } else {
                dir_x = rand_uniform(&rng_state) - 0.5;
                dir_y = rand_uniform(&rng_state) - 0.5;
            }
            
            // New position
            int new_x = x + (int)round(dir_x);
            int new_y = y + (int)round(dir_y);
            
            // Bounds check
            new_x = max(1, min(width - 2, new_x));
            new_y = max(1, min(height - 2, new_y));
            
            int new_idx = new_y * width + new_x;
            
            // Height difference
            double delta_h = heightmap[idx] - heightmap[new_idx];
            double slope = max(delta_h, min_slope);
            double capacity = water * sediment_capacity * slope * 10.0;
            
            // Erosion or deposition
            if (delta_h > 0 && sediment < capacity) {
                double erode_amt = (capacity - sediment) * erosion_rate * dt;
                erode_amt = min(erode_amt, delta_h * 0.3);
                // Ensure we don't erode below zero
                double current_height = heightmap[idx];
                double max_erode = current_height;
                erode_amt = min(erode_amt, max_erode);
                heightmap[idx] = current_height - erode_amt;
                sediment += erode_amt;
            } else if (sediment > capacity) {
                double deposit_amt = (sediment - capacity) * deposition_rate * dt;
                heightmap[new_idx] += deposit_amt;
                sediment -= deposit_amt;
            }
            
            x = new_x;
            y = new_y;
            water *= (1.0 - evaporation * dt);
        }
    }
    """
    
    def __init__(self, params):
        """Initialize OpenCL context and kernel."""
        self.params = params
        self.ctx = None
        self.queue = None
        self.prg = None
        
        if HAS_OPENCL:
            try:
                # Try to create OpenCL context
                platforms = cl.get_platforms()
                devices = []
                for p in platforms:
                    try:
                        devices.extend(p.get_devices(device_type=cl.device_type.GPU))
                    except:
                        pass
                    try:
                        devices.extend(p.get_devices(device_type=cl.device_type.CPU))
                    except:
                        pass
                
                if not devices:
                    return
                
                # OpenCL is problematic on Apple Silicon - disable for now
                # Keep the infrastructure in case it gets fixed
                print("OpenCL available but disabled for Apple Silicon compatibility")
                return
                
                # The following code is kept for reference but not used:
                # try CPU first (more reliable on Apple Silicon)
                cpu_devices = []
                try:
                    cpu_devices = [d for p in platforms for d in p.get_devices(device_type=cl.device_type.CPU)]
                except:
                    pass
                
                if cpu_devices:
                    self.ctx = cl.Context(devices=[cpu_devices[0]])
                    print("Using OpenCL CPU")
                else:
                    self.ctx = cl.Context(devices=[devices[0]])
                    print("Using OpenCL GPU")
                
                self.queue = cl.CommandQueue(self.ctx)
                
                # Build with error output and OpenCL C version flag
                build_opts = ["-cl-std=CL2.0"]
                try:
                    self.prg = cl.Program(self.ctx, self.KERNEL_SRC).build(options=build_opts)
                except cl.RuntimeError as e:
                    print(f"OpenCL build failed: {e}")
                    # Print build log
                    build_log = self.prg.get_build_info(devices[0], cl.program_build_info.LOG)
                    print(f"Build log: {build_log}")
                    raise
                
                print("Using OpenCL acceleration")
            except Exception as e:
                print(f"OpenCL initialization failed: {e}")
    
    def simulate(self, heightmap, num_particles):
        """Run erosion simulation on GPU."""
        if self.ctx is None:
            return None
        
        width, height = heightmap.shape
        h_flat = heightmap.flatten().astype(np.float64)
        
        mf = cl.mem_flags
        h_buf = cl.Buffer(self.ctx, mf.READ_WRITE, h_flat.nbytes)
        cl.enqueue_copy(self.queue, h_buf, h_flat)
        
        # Parameters
        p = self.params
        dt = p.get('dt', 0.02)
        
        self.prg.erode(
            self.queue, (num_particles,), None,
            h_buf,
            np.int32(width), np.int32(height),
            np.float64(p.get('inertia', 0.05)),
            np.float64(p.get('erosion_rate', 0.3) * dt * 10),
            np.float64(p.get('deposition_rate', 0.3) * dt * 5),
            np.float64(p.get('sediment_capacity', 0.01) * 100),
            np.float64(p.get('evaporation', 0.02) * dt),
            np.float64(p.get('min_slope', 0.01)),
            np.float64(dt),
            np.int32(num_particles),
            np.uint32(p.get('seed', 42))
        )
        
        self.queue.finish()
        cl.enqueue_copy(self.queue, h_flat, h_buf)
        
        return h_flat.reshape(height, width)


# ============================================================================
# PyTorch/MPS GPU Implementation
# ============================================================================

class MPSScalarErosion:
    """PyTorch/MPS-based hydraulic erosion using vectorized particle simulation.
    
    Uses PyTorch tensors on the MPS (Metal Performance Shaders) device for GPU acceleration.
    Processes all particles in parallel using vectorized operations.
    """
    
    def __init__(self, params):
        """Initialize MPS erosion with parameters."""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        if not HAS_MPS:
            raise RuntimeError("MPS not available on this device")
        
        self.device = torch.device('mps')
        self.params = params
        
        # Extract parameters
        self.inertia = params.get('inertia', 0.05)
        self.erosion_rate = params.get('erosion_rate', 0.3)
        self.deposition_rate = params.get('deposition_rate', 0.3)
        self.sediment_capacity = params.get('sediment_capacity', 0.01)
        self.evaporation = params.get('evaporation', 0.02)
        self.min_slope = params.get('min_slope', 0.01)
        self.dt = params.get('dt', 0.02)
        self.seed = params.get('seed', 42)
        
        # Scale by dt
        self.erosion_scale = self.dt
        self.deposition_scale = self.dt
        self.evaporation_scale = self.dt
        
        print(f"Initialized MPS erosion on {self.device}")
    
    def simulate(self, heightmap, num_particles, return_maps=False):
        """Run erosion simulation on MPS GPU."""
        import torch.nn.functional as F
        
        width = heightmap.shape[1]
        height = heightmap.shape[0]
        
        # Convert to PyTorch tensor on MPS
        h = torch.from_numpy(heightmap.astype(np.float32)).to(self.device)
        
        # Output maps
        velocity_x = torch.zeros((height, width), dtype=torch.float32, device=self.device)
        velocity_y = torch.zeros((height, width), dtype=torch.float32, device=self.device)
        speed_sum = torch.zeros((height, width), dtype=torch.float32, device=self.device)
        speed_count = torch.zeros((height, width), dtype=torch.float32, device=self.device)
        deposit_map = torch.zeros((height, width), dtype=torch.float32, device=self.device)
        pickup_map = torch.zeros((height, width), dtype=torch.float32, device=self.device)
        spawn_count = torch.zeros((height, width), dtype=torch.float32, device=self.device)
        
        # Process in batches for memory efficiency
        batch_size = 5000
        seed = self.seed
        
        for batch in range(0, num_particles, batch_size):
            current_batch = min(batch_size, num_particles - batch)
            if batch % 10000 == 0:
                print(f"    MPS Batch {batch}/{num_particles}")
            
            # Set seed for reproducibility
            torch.manual_seed(seed + batch)
            
            # Random start positions
            pos_x = torch.randint(1, width - 1, (current_batch,), device=self.device)
            pos_y = torch.randint(1, height - 1, (current_batch,), device=self.device)
            
            # Track spawn positions
            for i in range(current_batch):
                px = pos_x[i].item()
                py = pos_y[i].item()
                if 0 <= px < width and 0 <= py < height:
                    spawn_count[py, px] += 1
            
            # Particle state
            water = torch.ones(current_batch, dtype=torch.float32, device=self.device)
            sediment = torch.zeros(current_batch, dtype=torch.float32, device=self.device)
            dir_x = torch.zeros(current_batch, dtype=torch.float32, device=self.device)
            dir_y = torch.zeros(current_batch, dtype=torch.float32, device=self.device)
            
            max_steps = int(1.0 / max(self.evaporation, 0.0001)) + 5
            
            for step in range(max_steps):
                # Current height at particle positions
                current_h = h[pos_y, pos_x]
                
                # Gradient using gather
                # Get neighbors with clamping
                left_x = torch.clamp(pos_x - 1, 1, width - 2)
                right_x = torch.clamp(pos_x + 1, 1, width - 2)
                up_y = torch.clamp(pos_y - 1, 1, height - 2)
                down_y = torch.clamp(pos_y + 1, 1, height - 2)
                
                grad_x = (h[pos_y, right_x] - h[pos_y, left_x]) / 2.0
                grad_y = (h[down_y, pos_x] - h[up_y, pos_x]) / 2.0
                
                # Update direction with inertia
                dir_x = dir_x * self.inertia - grad_x * (1 - self.inertia)
                dir_y = dir_y * self.inertia - grad_y * (1 - self.inertia)
                
                # Normalize direction
                dir_len = torch.sqrt(dir_x ** 2 + dir_y ** 2 + 1e-8)
                dir_x = dir_x / dir_len
                dir_y = dir_y / dir_len
                
                # Move particles
                new_x = torch.clamp(pos_x + torch.round(dir_x).long(), 1, width - 2)
                new_y = torch.clamp(pos_y + torch.round(dir_y).long(), 1, height - 2)
                
                # Height difference
                new_h = h[new_y, new_x]
                delta_h = current_h - new_h
                
                # Slope and capacity
                slope = torch.clamp(delta_h, min=self.min_slope)
                capacity = water * self.sediment_capacity * slope * 10
                
                # Erosion
                erode_mask = (delta_h > 0) & (sediment < capacity)
                erode_inds = torch.where(erode_mask)[0]
                if len(erode_inds) > 0:
                    eAmt = torch.minimum(
                        (capacity[erode_inds] - sediment[erode_inds]) * self.erosion_rate * self.erosion_scale,
                        delta_h[erode_inds] * 0.3
                    )
                    # Apply erosion - need to use .item() for Python indexing
                    for i in range(len(erode_inds)):
                        idx = erode_inds[i]
                        px = pos_x[idx].item()
                        py = pos_y[idx].item()
                        if 0 <= px < width - 1 and 0 <= py < height - 1:
                            h[py, px] -= eAmt[i]
                            pickup_map[py, px] += eAmt[i]
                    sediment[erode_inds] += eAmt
                
                # Deposition
                deposit_mask = ~erode_mask & (sediment > 0)
                deposit_inds = torch.where(deposit_mask)[0]
                if len(deposit_inds) > 0:
                    dAmt = torch.minimum(sediment[deposit_inds] * self.deposition_rate * self.deposition_scale, -delta_h[deposit_inds])
                    dAmt = torch.clamp(dAmt, min=0)
                    for i in range(len(deposit_inds)):
                        idx = deposit_inds[i]
                        px = new_x[idx].item()
                        py = new_y[idx].item()
                        if 0 <= px < width - 1 and 0 <= py < height - 1:
                            h[py, px] += dAmt[i]
                            deposit_map[py, px] += dAmt[i]
                    sediment[deposit_inds] -= dAmt
                
                # Evaporation
                water *= (1 - self.evaporation * self.evaporation_scale)
                
                # Track velocity
                speed = torch.sqrt(dir_x ** 2 + dir_y ** 2)
                for i in range(current_batch):
                    vx = new_x[i].item()
                    vy = new_y[i].item()
                    if 0 <= vx < width and 0 <= vy < height:
                        velocity_x[vy, vx] += dir_x[i].item()
                        velocity_y[vy, vx] += dir_y[i].item()
                        speed_sum[vy, vx] += speed[i].item()
                        speed_count[vy, vx] += 1
                
                # Update position
                pos_x = new_x
                pos_y = new_y
                
                # Stop if water evaporated
                if torch.all(water < 0.001):
                    break
        
        # Convert back to numpy
        result = {
            'heightmap': h.cpu().numpy(),
            'velocity_x': velocity_x.cpu().numpy(),
            'velocity_y': velocity_y.cpu().numpy(),
            'speed': (speed_sum / torch.clamp(speed_count, min=1)).cpu().numpy(),
            'deposit': deposit_map.cpu().numpy(),
            'pickup': pickup_map.cpu().numpy(),
            'spawn_density': spawn_count.cpu().numpy()
        }
        
        if return_maps:
            return result
        else:
            return result['heightmap']


# ============================================================================
# Numba/SIMD CPU Implementation
# ============================================================================

@njit(parallel=True, fastmath=True)
def compute_gradients_numba(heightmap):
    """Compute heightmap gradients using Numba."""
    height, width = heightmap.shape
    gx = np.zeros((height, width), dtype=np.float64)
    gy = np.zeros((height, width), dtype=np.float64)
    
    for y in prange(1, height - 1):
        for x in range(1, width - 1):
            gx[y, x] = (heightmap[y, x + 1] - heightmap[y, x - 1]) / 2.0
            gy[y, x] = (heightmap[y + 1, x] - heightmap[y - 1, x]) / 2.0
    
    return gx, gy


def simulate_numba(heightmap, num_particles, params):
    """
    Numba-accelerated hydraulic erosion.
    
    Uses JIT compilation for SIMD optimization.
    """
    width = heightmap.shape[1]
    height = heightmap.shape[0]
    size = width * height
    
    # Flatten for numba
    heights = heightmap.flatten().astype(np.float64)
    
    # Neighbor offsets
    offsets = np.array([-1, 1, -width, width, -width-1, -width+1, width-1, width+1], dtype=np.int32)
    
    # Random seed
    np.random.seed(params.get('seed', 42))
    
    # Parameters
    inertia = params.get('inertia', 0.05)
    min_slope = params.get('min_slope', 0.01)
    capacity = params.get('sediment_capacity', 0.01) * 100
    deposition = params.get('deposition_rate', 0.3)
    erosion_rate = params.get('erosion_rate', 0.3)
    evaporation = params.get('evaporation', 0.02)
    dt = params.get('dt', 0.02)
    
    # Scale by dt
    erosion_rate *= dt * 10
    deposition *= dt * 5
    evaporation *= dt
    
    for p in range(num_particles):
        # Random start
        x = np.random.randint(2, width - 2)
        y = np.random.randint(2, height - 2)
        idx = y * width + x
        
        water = 1.0
        sediment = 0.0
        dir_x = 0.0
        dir_y = 0.0
        
        while water > 0.001:
            cx = idx % width
            cy = idx // width
            
            # Gradient
            grad_x = 0.0
            grad_y = 0.0
            
            for off in offsets:
                n_idx = idx + off
                if 0 <= n_idx < size:
                    n_x = n_idx % width
                    n_y = n_idx // width
                    dx = n_x - cx
                    dy = n_y - cy
                    grad_x += (heights[idx] - heights[n_idx]) * dx
                    grad_y += (heights[idx] - heights[n_idx]) * dy
            
            # Direction
            dir_x = dir_x * inertia - grad_x * (1 - inertia)
            dir_y = dir_y * inertia - grad_y * (1 - inertia)
            
            dir_len = np.sqrt(dir_x * dir_x + dir_y * dir_y)
            if dir_len > 0.0001:
                dir_x /= dir_len
                dir_y /= dir_len
            else:
                dir_x = np.random.uniform(-1, 1)
                dir_y = np.random.uniform(-1, 1)
                dir_len = np.sqrt(dir_x**2 + dir_y**2)
                dir_x /= dir_len
                dir_y /= dir_len
            
            # Move
            new_x = max(1, min(width - 2, cx + int(np.round(dir_x))))
            new_y = max(1, min(height - 2, cy + int(np.round(dir_y))))
            new_idx = new_y * width + new_x
            
            if new_idx == idx:
                new_x = max(1, min(width - 2, cx + np.random.randint(-1, 2)))
                new_y = max(1, min(height - 2, cy + np.random.randint(-1, 2)))
                new_idx = new_y * width + new_x
            
            # Height change
            delta_h = heights[idx] - heights[new_idx]
            slope = max(delta_h, min_slope)
            water_capacity = water * capacity * slope
            
            # Erosion
            if delta_h > 0 and sediment < water_capacity:
                erode_amt = min((water_capacity - sediment) * erosion_rate, delta_h * 0.5)
                # Ensure we don't erode below zero
                current_height = heights[idx]
                max_erode = current_height  # Can only erode what's available
                erode_amt = min(erode_amt, max_erode)
                heights[idx] = current_height - erode_amt
                sediment += erode_amt
            
            # Deposition
            elif sediment > water_capacity:
                deposit_amt = (sediment - water_capacity) * deposition
                heights[new_idx] += deposit_amt
                sediment -= deposit_amt
            
            idx = new_idx
            water *= (1 - evaporation)
        
        if (p + 1) % 5000 == 0:
            print(f"    Particle {p + 1}/{num_particles}")
    
    return heights.reshape(height, width)


# ============================================================================
# Vectorized NumPy Implementation
# ============================================================================

def simulate_vectorized(heightmap, num_particles, params):
    """
    Fully vectorized hydraulic erosion using NumPy.
    
    Processes particles in batches for speed.
    
    Returns:
        dict with:
            'heightmap': eroded heightmap
            'velocity_x': flow direction X component (average)
            'velocity_y': flow direction Y component (average)  
            'speed': average particle speed magnitude
            'deposit': sediment deposit map
            'pickup': sediment pickup map
            'spawn_density': particle spawn density with gaussian blur
    """
    width = heightmap.shape[1]
    height = heightmap.shape[0]
    
    inertia = params.get('inertia', 0.05)
    erosion_rate = params.get('erosion_rate', 0.3)
    deposition_rate = params.get('deposition_rate', 0.3)
    sediment_capacity = params.get('sediment_capacity', 0.01)
    evaporation = params.get('evaporation', 0.02)
    min_slope = params.get('min_slope', 0.01)
    dt = params.get('dt', 0.02)
    seed = params.get('seed', 42)
    
    # Scale by dt (simpler approach)
    erosion_rate *= dt
    deposition_rate *= dt
    evaporation *= dt
    
    h = heightmap.copy().astype(np.float64)
    
    # Output maps
    velocity_x = np.zeros((height, width), dtype=np.float64)
    velocity_y = np.zeros((height, width), dtype=np.float64)
    speed_sum = np.zeros((height, width), dtype=np.float64)
    speed_count = np.zeros((height, width), dtype=np.float64)
    deposit_map = np.zeros((height, width), dtype=np.float64)
    pickup_map = np.zeros((height, width), dtype=np.float64)
    spawn_count = np.zeros((height, width), dtype=np.float64)
    
    batch_size = 5000
    for batch in range(0, num_particles, batch_size):
        current_batch = min(batch_size, num_particles - batch)
        if batch % 10000 == 0:
            print(f"    Batch {batch}/{num_particles}")
        
        np.random.seed(seed + batch)
        
        pos_x = np.random.randint(1, width - 1, size=current_batch)
        pos_y = np.random.randint(1, height - 1, size=current_batch)
        
        # Track spawn positions (only on first step of each particle)
        for i in range(current_batch):
            spawn_count[pos_y[i], pos_x[i]] += 1
        
        water = np.ones(current_batch, dtype=np.float64)
        sediment = np.zeros(current_batch, dtype=np.float64)
        dir_x = np.zeros(current_batch, dtype=np.float64)
        dir_y = np.zeros(current_batch, dtype=np.float64)
        
        max_steps = int(1.0 / max(evaporation, 0.0001)) + 5
        
        for step in range(max_steps):
            indices = pos_y * width + pos_x
            current_h = h.flat[indices]
            
            # Gradient
            grad_x = (h[pos_y, np.clip(pos_x + 1, 1, width - 2)] - 
                     h[pos_y, np.clip(pos_x - 1, 1, width - 2)]) / 2.0
            grad_y = (h[np.clip(pos_y + 1, 1, height - 2), pos_x] - 
                     h[np.clip(pos_y - 1, 1, height - 2), pos_x]) / 2.0
            
            dir_x = dir_x * inertia - grad_x * (1 - inertia)
            dir_y = dir_y * inertia - grad_y * (1 - inertia)
            
            dir_len = np.sqrt(dir_x**2 + dir_y**2)
            mask = dir_len > 1e-6
            dir_x[mask] /= dir_len[mask]
            dir_y[mask] /= dir_len[mask]
            
            # Move
            new_x = np.clip(pos_x + np.round(dir_x).astype(int), 1, width - 2)
            new_y = np.clip(pos_y + np.round(dir_y).astype(int), 1, height - 2)
            new_indices = new_y * width + new_x
            
            # Height difference
            new_h = h.flat[new_indices]
            delta_h = current_h - new_h
            
            slope = np.maximum(delta_h, min_slope)
            # Moderate capacity - allows some transport but also some deposition
            capacity = water * sediment_capacity * slope * 10
            
            # Erosion
            erode_mask = (delta_h > 0) & (sediment < capacity)
            erode_inds = np.where(erode_mask)[0]
            if len(erode_inds) > 0:
                eAmt = np.minimum(
                    (capacity[erode_inds] - sediment[erode_inds]) * erosion_rate,
                    delta_h[erode_inds] * 0.3
                )
                for j, i in enumerate(erode_inds):
                    if eAmt[j] > 0:
                        idx = indices[i]
                        current_h_val = h.flat[idx]
                        # Ensure we don't erode below zero
                        max_erode = current_h_val
                        eAmt[j] = min(eAmt[j], max_erode)
                        h.flat[idx] = current_h_val - eAmt[j]
                        sediment[i] += eAmt[j]
                        # Track sediment pickup
                        pickup_map.flat[idx] += eAmt[j]
            
            # Deposition
            deposit_mask = (delta_h <= 0) & (sediment > capacity)
            deposit_inds = np.where(deposit_mask)[0]
            if len(deposit_inds) > 0:
                dAmt = (sediment[deposit_inds] - capacity[deposit_inds]) * deposition_rate
                for j, i in enumerate(deposit_inds):
                    if dAmt[j] > 0:
                        new_idx = new_indices[i]
                        h.flat[new_idx] += dAmt[j]
                        sediment[i] -= dAmt[j]
                        # Track sediment deposition
                        deposit_map.flat[new_idx] += dAmt[j]
            
            # Track velocity (flow direction) at current position
            # Simple accumulation with gaussian blur at the end (faster)
            for i in range(current_batch):
                idx = indices[i]
                if mask[i]:
                    velocity_x.flat[idx] += dir_x[i]
                    velocity_y.flat[idx] += dir_y[i]
            
            pos_x = new_x
            pos_y = new_y
            indices = new_indices
            water *= (1 - evaporation)
            
            if np.sum(water > 0.001) == 0:
                # Deposit any remaining suspended sediment when water evaporates
                if current_batch > 0:
                    active_mask = sediment > 0
                    if np.any(active_mask):
                        deposit_inds = indices[active_mask]
                        deposit_amt = sediment[active_mask]
                        deposit_map.flat[deposit_inds] += deposit_amt
                break
    
    # --- Process and normalize output maps ---
    
    # Normalize velocity to [0, 1] range (no gaussian blur)
    max_vx = np.abs(velocity_x).max()
    max_vy = np.abs(velocity_y).max()
    max_vel = max(max_vx, max_vy, 1e-10)
    
    avg_velocity_x = velocity_x / max_vel
    avg_velocity_y = velocity_y / max_vel
    avg_speed = np.sqrt(velocity_x**2 + velocity_y**2) / max_vel
    
    # Normalize deposit map to [0, maxDepositAmount]
    max_deposit = deposit_map.max()
    if max_deposit > 0:
        deposit_normalized = deposit_map / max_deposit
    else:
        deposit_normalized = deposit_map.copy()
    
    # Normalize pickup map to [0, maxPickupAmount]
    max_pickup = pickup_map.max()
    if max_pickup > 0:
        pickup_normalized = pickup_map / max_pickup
    else:
        pickup_normalized = pickup_map.copy()
    
    # Use spawn_count directly without gaussian blur
    spawn_density = spawn_count.astype(np.float64)
    
    # Normalize spawn density to [0, 1]
    max_spawn = spawn_density.max()
    if max_spawn > 0:
        spawn_density = spawn_density / max_spawn
    
    return {
        'heightmap': h,
        'velocity_x': avg_velocity_x,
        'velocity_y': avg_velocity_y,
        'speed': avg_speed,
        'deposit': deposit_normalized,
        'pickup': pickup_normalized,
        'spawn_density': spawn_density,
        'max_deposit': max_deposit,
        'max_pickup': max_pickup,
    }


# ============================================================================
# Main Simulator Class
# ============================================================================

class HydraulicErosionSimulator:
    """
    Main hydraulic erosion simulator.
    
    Automatically selects best available acceleration:
    1. PyTorch/MPS (Metal on Apple Silicon)
    2. OpenCL/GPU (fastest)
    3. Vectorized NumPy (fast, reliable)
    4. Numba/SIMD (slow, deprecated)
    """
    
    def __init__(self, params, use_gpu=True, use_mps=False):
        """
        Initialize simulator with parameters.
        
        Args:
            params: Dictionary of simulation parameters
            use_gpu: Whether to attempt GPU acceleration (OpenCL)
            use_mps: Whether to use PyTorch/MPS (Metal on Apple Silicon)
        """
        self.params = params
        self.use_gpu = use_gpu and HAS_OPENCL
        self.use_mps = use_mps and HAS_TORCH and HAS_MPS
        self.method = None
        
        # Priority: MPS > OpenCL > NumPy
        if self.use_mps:
            try:
                self.mps = MPSScalarErosion(params)
                self.method = 'mps'
                print("Using PyTorch/MPS GPU acceleration (Metal)")
                return
            except Exception as e:
                print(f"MPS initialization failed: {e}, falling back to other methods")
        
        if use_gpu and HAS_OPENCL:
            self.opencl = OpenCLErosion(params)
            if self.opencl.ctx is not None:
                self.method = 'opencl'
                print("Using OpenCL GPU acceleration")
                return
        
        # Use vectorized NumPy as default (fast and reliable)
        self.method = 'vectorized'
        print("Using NumPy vectorized acceleration")
    
    def simulate(self, heightmap, num_particles, return_maps=False):
        """
        Run hydraulic erosion simulation.
        
        Args:
            heightmap: Input heightmap array
            num_particles: Number of raindrop particles
            return_maps: If True, returns dict with all output maps
            
        Returns:
            If return_maps=False: eroded heightmap (numpy array)
            If return_maps=True: dict with heightmap and all output maps
        """
        # Priority: MPS > OpenCL > NumPy
        if self.method == 'mps':
            result = self.mps.simulate(heightmap, num_particles, return_maps=True)
            if return_maps:
                return result
            else:
                return result['heightmap']
        
        if self.method == 'opencl':
            result = self.opencl.simulate(heightmap, num_particles)
            if result is not None:
                return result
        
        # Use vectorized (default)
        result = simulate_vectorized(heightmap, num_particles, self.params)
        
        if return_maps:
            return result
        else:
            return result['heightmap']


# ============================================================================
# Thermal Erosion
# ============================================================================

def apply_thermal_erosion(heightmap, talus_angle, iterations):
    """
    Apply thermal erosion to smooth sharp peaks and distribute material.
    
    Uses a simple diffusion model where material slides down slopes exceeding
    the talus angle until equilibrium is reached.
    
    Args:
        heightmap: 2D numpy array of terrain heights
        talus_angle: threshold slope angle (in height units); slopes steeper than
                     this will shed material to neighbors
        iterations: number of passes over the heightmap
    
    Returns:
        eroded heightmap after thermal smoothing
    """
    height, width = heightmap.shape
    terrain = heightmap.copy()
    
    for _ in range(iterations):
        # Create padded version for neighbor access
        padded = np.pad(terrain, 1, mode='edge')
        
        # For each cell, compute differences with 4 neighbors
        # Up, Down, Left, Right
        diffs = np.array([
            padded[1:-1, 0:-2] - terrain,  # left
            padded[1:-1, 2:] - terrain,    # right  
            padded[0:-2, 1:-1] - terrain,  # up
            padded[2:, 1:-1] - terrain,   # down
        ])
        
        # Only consider positive differences (where material would fall)
        # and where slope exceeds talus_angle
        valid_diffs = np.maximum(diffs, 0)
        
        # Find max slope direction for each cell
        max_diff = np.max(valid_diffs, axis=0)
        
        # Calculate talus flux - amount that exceeds talus_angle
        flux = np.maximum(max_diff - talus_angle, 0)
        
        # Limit flux to not move more than half the height difference
        flux = np.minimum(flux, max_diff / 2)
        
        # Create output
        new_terrain = terrain.copy()
        
        # For cells with flux, distribute to lowest neighbor
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor_i, neighbor_j = np.where(
                (padded[1+di:height+1+di, 1+dj:width+1+dj] - terrain) < -talus_angle
            )
            
            if len(neighbor_i) > 0:
                # This neighbor is lower - receive some material
                # Compute flux to this direction
                diff = padded[1+di:height+1+di, 1+dj:width+1+dj] - terrain
                dir_flux = np.maximum(diff - talus_angle, 0)
                dir_flux = np.minimum(dir_flux, np.maximum(diff, 0) / 2)
                
                # Add to new terrain (receive) and subtract from source
                new_terrain[neighbor_i, neighbor_j] += dir_flux[neighbor_i, neighbor_j] * 0.5
                terrain[neighbor_i, neighbor_j] -= dir_flux[neighbor_i, neighbor_j] * 0.5
        
        # Alternative simplified approach: just smooth slopes above talus
        for i in range(height):
            for j in range(width):
                h = terrain[i, j]
                neighbors = []
                for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < height and 0 <= nj < width:
                        neighbors.append((terrain[ni, nj], ni, nj))
                
                for nh, ni, nj in neighbors:
                    diff = h - nh
                    if diff > talus_angle:
                        # Transfer material
                        transfer = (diff - talus_angle) / 2
                        terrain[i, j] -= transfer
                        terrain[ni, nj] += transfer
    
    return terrain


def thermal_erosion_iteration(heightmap, talus_angle):
    """
    Single iteration of thermal erosion - vectorized version.
    Material at each cell moves to neighbors if slope exceeds talus_angle.
    """
    height, width = heightmap.shape
    terrain = heightmap.copy().astype(np.float64)
    
    # Get 4 neighbors with edge padding
    left = np.pad(terrain[:, :-1], ((0, 0), (1, 0)), mode='edge')
    right = np.pad(terrain[:, 1:], ((0, 0), (0, 1)), mode='edge')
    up = np.pad(terrain[:-1, :], ((1, 0), (0, 0)), mode='edge')
    down = np.pad(terrain[1:, :], ((0, 1), (0, 0)), mode='edge')
    
    # Calculate differences to each neighbor
    diff_left = terrain - left
    diff_right = terrain - right
    diff_up = terrain - up
    diff_down = terrain - down
    
    # Stack all diffs and find max slope
    all_diffs = np.stack([diff_left, diff_right, diff_up, diff_down])
    max_diff = np.max(all_diffs, axis=0)
    
    # Only erode where slope > talus
    valid_erosion = max_diff > talus_angle
    
    if not np.any(valid_erosion):
        return terrain
    
    # Calculate flux: amount exceeding talus, capped at half the height
    flux = np.minimum(np.maximum(max_diff - talus_angle, 0), max_diff / 2)
    
    # Count how many directions have valid erosion
    valid_dirs = ((all_diffs > talus_angle).sum(axis=0)).astype(float)
    valid_dirs = np.maximum(valid_dirs, 1)  # avoid divide by zero
    
    # Flux per direction
    flux_per_dir = flux / valid_dirs
    
    # Start with new terrain
    new_terrain = terrain.copy()
    
    # Subtract from source cells (eroding cells)
    subtract = flux * np.ones((height, width))
    new_terrain[valid_erosion] -= subtract[valid_erosion]
    
    # Add to receiving neighbors (those that are lower - positive diff means neighbor is lower)
    # For LEFT neighbor: diff_left > talus means cell j gives to j-1
    # mask_left[j]=True means cell j erodes, add to j-1 (left neighbor)
    mask_left = (diff_left > talus_angle)
    new_terrain += np.pad(mask_left[:, :-1], ((0, 0), (0, 1)), mode='constant', constant_values=0) * flux_per_dir
    
    # For RIGHT neighbor: diff_right > talus means cell j gives to j+1
    # mask_right[j]=True means cell j erodes, add to j+1 (right neighbor)
    mask_right = (diff_right > talus_angle)
    new_terrain += np.pad(mask_right[:, 1:], ((0, 0), (1, 0)), mode='constant', constant_values=0) * flux_per_dir
    
    # For UP neighbor: diff_up > talus means cell i gives to i-1
    # mask_up[i]=True means cell i erodes, add to i-1 (upper neighbor)
    mask_up = (diff_up > talus_angle)
    new_terrain += np.pad(mask_up[:-1, :], ((0, 1), (0, 0)), mode='constant', constant_values=0) * flux_per_dir
    
    # For DOWN neighbor: diff_down > talus means cell i gives to i+1
    # mask_down[i]=True means cell i erodes, add to i+1 (lower neighbor)
    mask_down = (diff_down > talus_angle)
    new_terrain += np.pad(mask_down[1:, :], ((1, 0), (0, 0)), mode='constant', constant_values=0) * flux_per_dir
    
    return new_terrain


# ============================================================================
# Command Line Interface
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Apply hydraulic erosion to heightmap terrain',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s input.png output.png
  %(prog)s terrain.tif eroded.tif --particles 50000 --erosion_rate 0.3
  %(prog)s input.png output.png --no-gpu --particles 10000

Particle Erosion Parameters (with sensible defaults):
  --particles          Number of raindrop particles (default: 50000)
  --iterations         Number of erosion passes (default: 1)
  --dt                 Time step for simulation (default: 0.02)
  --inertia            Direction inertia 0-1 (default: 0.05)
  --sediment_capacity  Base sediment capacity (default: 0.01)
  --deposition_rate    Deposition rate 0-1 (default: 0.3)
  --erosion_rate       Erosion rate 0-1 (default: 0.3)
  --evaporation       Evaporation rate 0-1 (default: 0.02)
  --min_slope          Minimum slope (default: 0.01)
  --seed               Random seed (default: 42)

Acceleration Options:
  --no-gpu            Disable GPU acceleration, use CPU only
        """
    )
    
    parser.add_argument('input', help='Input heightmap image')
    parser.add_argument('output', help='Output eroded heightmap image')
    
    parser.add_argument('--particles', '-n', type=int, default=1000,
                       help='Number of raindrop particles (default: 1000)')
    parser.add_argument('--iterations', '-i', type=int, default=100,
                       help='Number of erosion passes (default: 100)')
    parser.add_argument('--dt', type=float, default=0.5,
                       help='Time step for simulation (default: 0.5)')
    
    # Erosion parameters
    parser.add_argument('--inertia', type=float, default=0.015,
                       help='Direction inertia 0-1 (default: 0.015)')
    parser.add_argument('--sediment_capacity', type=float, default=0.2,
                       help='Sediment capacity (default: 0.2)')
    parser.add_argument('--deposition_rate', type=float, default=0.3,
                       help='Deposition rate 0-1 (default: 0.3)')
    parser.add_argument('--erosion_rate', type=float, default=1.0,
                       help='Erosion rate 0-1 (default: 1.0)')
    parser.add_argument('--evaporation', '-e', type=float, default=0.02,
                       help='Evaporation rate 0-1 (default: 0.02)')
    parser.add_argument('--min_slope', type=float, default=0.01,
                       help='Minimum slope (default: 0.01)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--log_base', type=float, default=0,
                       help='Log base for deposit/pickup visualization (0=linear, 2=log2, 10=log10, etc. default: 0)')
    
    # Thermal erosion parameters
    parser.add_argument('--thermal_iterations', type=int, default=0,
                       help='Number of thermal erosion iterations per hydraulic iteration (default: 0)')
    parser.add_argument('--talus_angle', type=float, default=0.5,
                       help='Talus angle threshold for thermal erosion (default: 0.5)')
    
    # Acceleration
    parser.add_argument('--no-gpu', action='store_true',
                       help='Disable GPU acceleration, use CPU only')
    parser.add_argument('--use-mps', action='store_true',
                       help='Use PyTorch/MPS GPU acceleration (Metal on Apple Silicon)')
    
    # Add MPS availability info to --help
    if HAS_TORCH and HAS_MPS:
        parser.description += '\n\nMPS (Metal) GPU: Available - use --use-mps to enable'
    elif HAS_TORCH and not HAS_MPS:
        parser.description += '\n\nMPS (Metal) GPU: Not available on this system'
    else:
        parser.description += '\n\nMPS (Metal) GPU: PyTorch not installed (pip install torch)'
    
    # Output options
    parser.add_argument('--params_file', type=str, default=None,
                       help='Save parameters to JSON file')
    parser.add_argument('--script_file', type=str, default=None,
                       help='Generate shell script to run erosion + render')
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Check input
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found", file=sys.stderr)
        sys.exit(1)
    
    # Build parameters
    params = {
        'inertia': args.inertia,
        'sediment_capacity': args.sediment_capacity,
        'deposition_rate': args.deposition_rate,
        'erosion_rate': args.erosion_rate,
        'evaporation': args.evaporation,
        'min_slope': args.min_slope,
        'seed': args.seed,
        'dt': args.dt,
        'log_base': args.log_base,
    }
    
    print(f"Loading heightmap from '{args.input}'...")
    heightmap, profile, mode = load_heightmap(args.input)
    print(f"  Loaded: {heightmap.shape}, dtype: {heightmap.dtype}")
    
    # Create simulator
    use_gpu = not args.no_gpu
    simulator = HydraulicErosionSimulator(params, use_gpu=use_gpu, use_mps=args.use_mps)
    
    # Run erosion
    print(f"Running hydraulic erosion ({args.particles} particles x {args.iterations} iterations)...")
    eroded = heightmap.copy()
    output_maps = None
    
    start_time = time.time()
    for iteration in range(args.iterations):
        print(f"  Iteration {iteration + 1}/{args.iterations}...")
        params['seed'] = args.seed + iteration * 10000
        result = simulator.simulate(eroded, args.particles, return_maps=True)
        eroded = result['heightmap']
        
        # Apply thermal erosion if requested
        if args.thermal_iterations > 0:
            print(f"    Applying thermal erosion ({args.thermal_iterations} iterations, talus={args.talus_angle})...")
            for t in range(args.thermal_iterations):
                eroded = thermal_erosion_iteration(eroded, args.talus_angle)
        
        if output_maps is None:
            # Accumulate maps across iterations
            output_maps = result
        else:
            # Add normalized maps directly (they're already [0,1] normalized)
            output_maps['deposit'] += result['deposit']
            output_maps['pickup'] += result['pickup']
            output_maps['velocity_x'] += result['velocity_x']
            output_maps['velocity_y'] += result['velocity_y']
            output_maps['speed'] += result['speed']
            output_maps['spawn_density'] += result['spawn_density']
    elapsed = time.time() - start_time
    
    print(f"  Erosion complete in {elapsed:.1f}s")
    
    # Save result
    print(f"Saving eroded heightmap to '{args.output}'...")
    save_heightmap(args.output, eroded, profile, mode)
    
    # Save additional output maps
    base, ext = os.path.splitext(args.output)
    
    height, width = eroded.shape
    
    # Save velocity/flow map (encode as RGB: R=vx, G=vy, B=speed)
    # Values are already normalized to [0, 1] range
    print(f"Saving velocity map to '{base}_velocity.png'...")
    vel_rgb = np.zeros((height, width, 3), dtype=np.float64)
    vel_rgb[:, :, 0] = np.clip((output_maps['velocity_x'] + 1) / 2, 0, 1)  # Bias to [0,1]
    vel_rgb[:, :, 1] = np.clip((output_maps['velocity_y'] + 1) / 2, 0, 1)  # Bias to [0,1]
    vel_rgb[:, :, 2] = np.clip(output_maps['speed'], 0, 1)  # Speed already [0,1]
    vel_img = Image.fromarray((vel_rgb * 255).astype(np.uint8))
    vel_img.save(f'{base}_velocity.png')
    
    # Save sediment deposit map (normalized [0, maxDepositAmount])
    print(f"Saving deposit map to '{base}_deposit.png'...")
    log_base = params.get('log_base', 0)
    deposit_max = output_maps['deposit'].max()
    if deposit_max > 0:
        if log_base > 0:
            # Log scale with specified base: log_base(1 + x/max) normalized to [0, 1]
            deposit_log = np.log1p(output_maps['deposit'] / deposit_max) / np.log(log_base)
            deposit_norm = deposit_log / deposit_log.max() if deposit_log.max() > 0 else deposit_log
        else:
            # Linear scale
            deposit_norm = output_maps['deposit'] / deposit_max
    else:
        deposit_norm = output_maps['deposit']
    deposit_img = Image.fromarray((np.clip(deposit_norm * 255, 0, 255)).astype(np.uint8))
    deposit_img.save(f'{base}_deposit.png')
    
    # Save sediment pickup map (normalized [0, maxPickupAmount])
    print(f"Saving pickup map to '{base}_pickup.png'...")
    pickup_max = output_maps['pickup'].max()
    if pickup_max > 0:
        if log_base > 0:
            # Log scale with specified base: log_base(1 + x/max) normalized to [0, 1]
            pickup_log = np.log1p(output_maps['pickup'] / pickup_max) / np.log(log_base)
            pickup_norm = pickup_log / pickup_log.max() if pickup_log.max() > 0 else pickup_log
        else:
            # Linear scale
            pickup_norm = output_maps['pickup'] / pickup_max
    else:
        pickup_norm = output_maps['pickup']
    pickup_img = Image.fromarray((np.clip(pickup_norm * 255, 0, 255)).astype(np.uint8))
    pickup_img.save(f'{base}_pickup.png')
    
    # Save spawn density map
    print(f"Saving spawn density to '{base}_spawn.png'...")
    spawn_img = Image.fromarray((output_maps['spawn_density'] * 255).astype(np.uint8))
    spawn_img.save(f'{base}_spawn.png')
    
    print("Done!")
    
    # Statistics
    print(f"\nHeightmap statistics:")
    print(f"  Original: min={heightmap.min():.6f}, max={heightmap.max():.6f}, mean={heightmap.mean():.6f}")
    print(f"  Eroded:   min={eroded.min():.6f}, max={eroded.max():.6f}, mean={eroded.mean():.6f}")
    print(f"  Change:   mean={eroded.mean() - heightmap.mean():.6f}, std={eroded.std() - heightmap.std():.6f}")
    
    # Save parameters to JSON file if requested
    if args.params_file:
        import json
        params_to_save = {
            'input': args.input,
            'output': args.output,
            'particles': args.particles,
            'iterations': args.iterations,
            'dt': args.dt,
            'inertia': args.inertia,
            'sediment_capacity': args.sediment_capacity,
            'deposition_rate': args.deposition_rate,
            'erosion_rate': args.erosion_rate,
            'evaporation': args.evaporation,
            'min_slope': args.min_slope,
            'seed': args.seed,
            'log_base': args.log_base,
            'no_gpu': args.no_gpu,
            'thermal_iterations': args.thermal_iterations,
            'talus_angle': args.talus_angle,
        }
        with open(args.params_file, 'w') as f:
            json.dump(params_to_save, f, indent=2)
        print(f"Parameters saved to '{args.params_file}'")
    
    # Generate shell script if requested
    if args.script_file:
        render_output = os.path.splitext(args.output)[0] + '_render.png'
        
        # Build the args string conditionally
        extra_args = ""
        if args.no_gpu:
            extra_args += " \\\n    --no-gpu"
        if args.log_base != 0:
            extra_args += f" \\\n    --log_base {args.log_base}"
        if args.thermal_iterations > 0:
            extra_args += f" \\\n    --thermal_iterations {args.thermal_iterations} \\\n    --talus_angle {args.talus_angle}"
        
        script_content = f'''#!/bin/bash
# Auto-generated script to run hydraulic erosion and render
# Generated at: {time.strftime("%Y-%m-%d %H:%M:%S")}

# Run erosion
python3 "{os.path.abspath(__file__)}" \\
    "{args.input}" \\
    "{args.output}" \\
    --particles {args.particles} \\
    --iterations {args.iterations} \\
    --dt {args.dt} \\
    --inertia {args.inertia} \\
    --sediment_capacity {args.sediment_capacity} \\
    --deposition_rate {args.deposition_rate} \\
    --erosion_rate {args.erosion_rate} \\
    --evaporation {args.evaporation} \\
    --min_slope {args.min_slope} \\
    --seed {args.seed}{extra_args}

# Render the eroded heightmap
python3 "{os.path.abspath("render_heightmap_blender.py")}" \\
    "{args.output}" \\
    "{render_output}"

echo "Done! Rendered image: {render_output}"
'''
        with open(args.script_file, 'w') as f:
            f.write(script_content)
        os.chmod(args.script_file, 0o755)
        print(f"Shell script generated: '{args.script_file}'")


if __name__ == '__main__':
    main()