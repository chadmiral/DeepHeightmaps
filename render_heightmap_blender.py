#!/usr/bin/env python3
"""
Render a heightmap as a 3D displaced plane in Blender.

Usage:
    python render_heightmap_blender.py <input_image> <output_image>

This script invokes Blender via command line to:
1. Create a plane with many subdivisions
2. Displace it using the input heightmap image
3. Add three-point lighting for nice visuals
4. Render and save the output
"""

import os
import sys
import subprocess
import argparse

# Path to Blender (adjust if needed)
BLENDER_PATH = "/Users/chad/Library/Application Support/Steam/steamapps/common/Blender/Blender.app/Contents/MacOS/Blender"


def create_blender_script(input_image, output_image, subdivisions=256):
    """Create the Blender Python script content."""
    
    # Normalize paths for Blender (use forward slashes)
    input_image_normalized = input_image.replace('\\', '/')
    output_image_normalized = os.path.abspath(output_image).replace('\\', '/')
    
    script = f'''
import bpy
import os
import math

# Clear existing scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# Delete all materials
for material in bpy.data.materials:
    bpy.data.materials.remove(material)

# Delete all meshes
for mesh in bpy.data.meshes:
    bpy.data.meshes.remove(mesh)

# Create a plane (centered at 0, 0 to match 0-10 coordinate space)
bpy.ops.mesh.primitive_plane_add(size=10, enter_editmode=False, align='WORLD', location=(0, 0, 0))
plane = bpy.context.active_object
plane.name = "HeightmapPlane"

# Add subdivision surface modifier for more detail (SIMPLE mode prevents rounded edges)
# Increased subdivisions by 2 additional levels
subsurf = plane.modifiers.new(name="Subdivision", type='SUBSURF')
subsurf.levels = 0
subsurf.render_levels = {subdivisions + 2}  # +2 additional levels
subsurf.levels = {subdivisions + 2}
subsurf.subdivision_type = 'SIMPLE'  # SIMPLE prevents rounded edges

# Apply the subdivision modifier
bpy.ops.object.modifier_apply(modifier="Subdivision")

# Set smooth shading
bpy.ops.object.shade_smooth()

# Load and setup the heightmap image
if not os.path.exists("{input_image_normalized}"):
    raise FileNotFoundError(f"Input image not found: {{input_image_normalized}}")

# Load image
img = bpy.data.images.load("{input_image_normalized}")

# Create a new material with height-based terrain materials
mat = bpy.data.materials.new(name="HeightmapMaterial")
mat.use_nodes = True
nodes = mat.node_tree.nodes
links = mat.node_tree.links

# Clear default nodes
for node in nodes:
    nodes.remove(node)

# Create nodes
output_node = nodes.new(type='ShaderNodeOutputMaterial')
output_node.location = (800, 0)

# Use the heightmap image as texture
tex_node = nodes.new(type='ShaderNodeTexImage')
tex_node.image = img
tex_node.location = (-400, 200)

# Get height value from the image
height_node = nodes.new(type='ShaderNodeSeparateColor')
height_node.location = (-200, 200)
links.new(tex_node.outputs['Color'], height_node.inputs['Color'])

# Use the blue channel as height (common for heightmaps)
height_val = height_node.outputs['Blue']

# Create color ramp for height-based material blending
height_ramp = nodes.new(type='ShaderNodeValToRGB')
height_ramp.location = (200, 200)
# Add elements to the color ramp
height_ramp.color_ramp.elements.new(0.4)
height_ramp.color_ramp.elements.new(0.7)
height_ramp.color_ramp.elements.new(0.9)
height_ramp.color_ramp.elements[0].color = (0.1, 0.2, 0.1, 1)  # Forest (dark green)
height_ramp.color_ramp.elements[0].position = 0.0
height_ramp.color_ramp.elements[1].color = (0.2, 0.5, 0.1, 1)  # Grass (green)
height_ramp.color_ramp.elements[1].position = 0.4
height_ramp.color_ramp.elements[2].color = (0.4, 0.35, 0.25, 1)  # Dirt (brown)
height_ramp.color_ramp.elements[2].position = 0.7
height_ramp.color_ramp.elements[3].color = (0.9, 0.9, 0.95, 1)  # Snow (white)
height_ramp.color_ramp.elements[3].position = 0.9
links.new(height_val, height_ramp.inputs['Fac'])

# Create separate BSDFs for each material type
bsdf_forest = nodes.new(type='ShaderNodeBsdfPrincipled')
bsdf_forest.location = (400, -200)
bsdf_forest.inputs['Base Color'].default_value = (0.08, 0.15, 0.05, 1)
bsdf_forest.inputs['Roughness'].default_value = 0.9

bsdf_grass = nodes.new(type='ShaderNodeBsdfPrincipled')
bsdf_grass.location = (400, -400)
bsdf_grass.inputs['Base Color'].default_value = (0.2, 0.45, 0.1, 1)
bsdf_grass.inputs['Roughness'].default_value = 0.85

bsdf_dirt = nodes.new(type='ShaderNodeBsdfPrincipled')
bsdf_dirt.location = (400, -600)
bsdf_dirt.inputs['Base Color'].default_value = (0.35, 0.25, 0.15, 1)
bsdf_dirt.inputs['Roughness'].default_value = 0.95

bsdf_snow = nodes.new(type='ShaderNodeBsdfPrincipled')
bsdf_snow.location = (400, -800)
bsdf_snow.inputs['Base Color'].default_value = (0.95, 0.95, 1.0, 1)
bsdf_snow.inputs['Roughness'].default_value = 0.3

# Use mix shaders to blend based on height
mix_forest_grass = nodes.new(type='ShaderNodeMixShader')
mix_forest_grass.location = (500, -300)
links.new(bsdf_forest.outputs['BSDF'], mix_forest_grass.inputs[1])
links.new(bsdf_grass.outputs['BSDF'], mix_forest_grass.inputs[2])

# Use Map Range node to convert height to blend factor
height_forest_grass = nodes.new(type='ShaderNodeMapRange')
height_forest_grass.location = (300, -300)
height_forest_grass.inputs[1].default_value = 0.0  # From Min
height_forest_grass.inputs[2].default_value = 0.5  # From Max
height_forest_grass.inputs[3].default_value = 0.0  # To Min
height_forest_grass.inputs[4].default_value = 1.0  # To Max
links.new(height_val, height_forest_grass.inputs[0])
links.new(height_forest_grass.outputs[0], mix_forest_grass.inputs[0])

# Use noise texture for slope/concavity variation
noise_tex = nodes.new(type='ShaderNodeTexNoise')
noise_tex.location = (300, -500)
noise_tex.inputs['Scale'].default_value = 5.0

mix_grass_dirt = nodes.new(type='ShaderNodeMixShader')
mix_grass_dirt.location = (600, -400)
links.new(mix_forest_grass.outputs[0], mix_grass_dirt.inputs[1])
links.new(bsdf_dirt.outputs['BSDF'], mix_grass_dirt.inputs[2])

# Use Map Range to blend grass to dirt
slope_noise = nodes.new(type='ShaderNodeMapRange')
slope_noise.location = (400, -500)
slope_noise.inputs[1].default_value = 0.3  # From Min
slope_noise.inputs[2].default_value = 0.7  # From Max
slope_noise.inputs[3].default_value = 0.0  # To Min
slope_noise.inputs[4].default_value = 1.0  # To Max
links.new(noise_tex.outputs['Fac'], slope_noise.inputs[0])
links.new(slope_noise.outputs[0], mix_grass_dirt.inputs[0])

mix_final = nodes.new(type='ShaderNodeMixShader')
mix_final.location = (700, -200)
links.new(mix_grass_dirt.outputs[0], mix_final.inputs[1])
links.new(bsdf_snow.outputs['BSDF'], mix_final.inputs[2])

# Use Map Range for snow at high elevations
snow_height = nodes.new(type='ShaderNodeMapRange')
snow_height.location = (500, -200)
snow_height.inputs[1].default_value = 0.6  # From Min
snow_height.inputs[2].default_value = 1.0  # From Max
snow_height.inputs[3].default_value = 0.0  # To Min
snow_height.inputs[4].default_value = 1.0  # To Max
links.new(height_val, snow_height.inputs[0])
links.new(snow_height.outputs[0], mix_final.inputs[0])

# Connect final mix directly to output node
links.new(mix_final.outputs[0], output_node.inputs['Surface'])

# Assign material to plane
plane.data.materials.append(mat)

# Add displacement modifier using the image
disp_mod = plane.modifiers.new(name="Displacement", type='DISPLACE')
disp_mod.strength = 2.0  # Reduced by 50% (was 2.0)

# Create a texture from the image
tex = bpy.data.textures.new("HeightmapTexture", type='IMAGE')
tex.image = img
tex.extension = 'EXTEND'  # Don't repeat the heightmap
tex.repeat_x = 10  # Scale the texture to fill the plane
tex.repeat_y = 10

# Set mapping mode to UV coordinates
disp_mod.texture_coords = 'UV'  # Use UV mapping instead of original coordinates
disp_mod.texture = tex

# Smooth the plane
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.normals_make_consistent(inside=False)
bpy.ops.object.mode_set(mode='OBJECT')

# Setup camera - Perfect isometric orthographic view to frame the 10x10 terrain
# Position along diagonal at 45 degrees to center (5, 5)
bpy.ops.object.camera_add(location=(10, -10, 10))
camera = bpy.context.active_object

# True isometric angle 
camera.location = (10, -10, 10)
camera.rotation_euler = (math.radians(54.736), 0, math.radians(45))

bpy.context.scene.camera = camera

# Switch to orthographic for isometric view
camera.data.type = 'ORTHO'
camera.data.ortho_scale = 19  # Tight fit with small margin

# Add sun light (key light)
bpy.ops.object.light_add(type='SUN', location=(5, -5, 10))
sun = bpy.context.active_object
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(45), math.radians(30), math.radians(30))

# Add fill light (softer)
bpy.ops.object.light_add(type='SUN', location=(-5, 5, 8))
fill = bpy.context.active_object
fill.data.energy = 1.0
fill.rotation_euler = (math.radians(45), math.radians(-30), math.radians(-30))

# Add rim light for depth
bpy.ops.object.light_add(type='POINT', location=(0, -8, 5))
rim = bpy.context.active_object
rim.data.energy = 200
rim.data.shadow_soft_size = 2

# Set render settings
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 128
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.render.film_transparent = False
scene.world = bpy.data.worlds.new("World")
scene.world.use_nodes = True
world_nodes = scene.world.node_tree.nodes
world_links = scene.world.node_tree.links

# Clear world nodes
for node in world_nodes:
    world_nodes.remove(node)

# Add background
bg_node = world_nodes.new(type='ShaderNodeBackground')
bg_node.inputs['Color'].default_value = (0.05, 0.05, 0.08, 1)
bg_node.inputs['Strength'].default_value = 0.5

world_output = world_nodes.new(type='ShaderNodeOutputWorld')
world_output.location = (300, 0)
world_links.new(bg_node.outputs['Background'], world_output.inputs['Surface'])

# Render
output_path = "{output_image_normalized}"
bpy.context.scene.render.filepath = output_path
bpy.ops.render.render(write_still=True)

# Save the .blend file
blend_path = "{output_image_normalized}".replace('.png', '.blend')
bpy.ops.wm.save_as_mainfile(filepath=blend_path)

print(f"Rendered to: {{output_path}}")
print(f"Saved .blend to: {{blend_path}}")
'''
    
    return script


def render_heightmap(input_image, output_image, blender_path=None):
    """Run Blender to render the heightmap."""
    
    if blender_path is None:
        blender_path = BLENDER_PATH
    
    if not os.path.exists(input_image):
        raise FileNotFoundError(f"Input image not found: {input_image}")
    
    # Create the Blender Python script
    script_content = create_blender_script(input_image, output_image)
    
    # Write script to a temporary file
    script_path = "/tmp/blender_render_script.py"
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    # Run Blender with the script
    cmd = [
        blender_path,
        "--background",
        "--python", script_path
    ]
    
    print(f"Running Blender: {' '.join(cmd)}")
    print(f"Input: {input_image}")
    print(f"Output: {output_image}")
    
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    
    # Print output for debugging
    if result.stdout:
        print("STDOUT:", result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr)
    
    if result.returncode != 0:
        raise RuntimeError(f"Blender failed with return code {result.returncode}")
    
    # Verify output was created
    if not os.path.exists(output_image):
        # Try to find any recently created PNG files
        import glob
        possible = glob.glob("/Users/chad/deepHeightMaps/*.png")
        possible.sort(key=os.path.getmtime, reverse=True)
        print(f"Expected output not found. Recent PNGs: {possible[:5]}")
        raise FileNotFoundError(f"Output image not created: {output_image}")
    
    print("Blender render complete!")
    
    # Clean up temp script
    if os.path.exists(script_path):
        os.remove(script_path)
    
    return output_image


def main():
    parser = argparse.ArgumentParser(description='Render heightmap as 3D terrain in Blender')
    parser.add_argument('input', help='Input heightmap image')
    parser.add_argument('output', help='Output rendered image')
    parser.add_argument('--blender', '-b', help='Path to Blender executable', default=BLENDER_PATH)
    parser.add_argument('--subdivisions', '-s', type=int, default=256, 
                        help='Plane subdivisions (default: 256)')
    
    args = parser.parse_args()
    
    render_heightmap(args.input, args.output, args.blender)


if __name__ == '__main__':
    main()