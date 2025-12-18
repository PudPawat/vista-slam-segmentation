#!/usr/bin/env python3
"""
Simple PLY viewer using matplotlib (no open3d required).
Supports basic 3D point cloud visualization with interactive controls.
"""

import numpy as np
import argparse
import os
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

def read_ply(filename):
    """Read PLY file and return points and colors."""
    points = []
    colors = []
    
    with open(filename, 'r') as f:
        # Read header
        header_lines = []
        vertex_count = 0
        has_color = False
        
        while True:
            line = f.readline().strip()
            header_lines.append(line)
            
            if line.startswith('element vertex'):
                vertex_count = int(line.split()[-1])
            if 'red' in line or 'green' in line or 'blue' in line:
                has_color = True
            if line == 'end_header':
                break
        
        # Read data
        for i in range(vertex_count):
            line = f.readline().strip().split()
            if len(line) >= 3:
                x, y, z = float(line[0]), float(line[1]), float(line[2])
                points.append([x, y, z])
                
                if has_color and len(line) >= 6:
                    r, g, b = int(line[3]), int(line[4]), int(line[5])
                    colors.append([r/255.0, g/255.0, b/255.0])
                else:
                    colors.append([0.5, 0.5, 0.5])  # Gray default
    
    return np.array(points), np.array(colors)

def main():
    parser = argparse.ArgumentParser(description="Simple PLY viewer using matplotlib")
    parser.add_argument("ply_path", type=str, help="Path to .ply point cloud file")
    parser.add_argument("--downsample", type=float, default=1.0, 
                       help="Downsample factor (0.1 = 10%% of points, default: 1.0 = all points)")
    args = parser.parse_args()
    
    if not os.path.isfile(args.ply_path):
        print(f"[✗] File not found: {args.ply_path}")
        return
    
    print(f"Loading PLY file: {args.ply_path}")
    points, colors = read_ply(args.ply_path)
    print(f"Loaded {len(points)} points")
    
    # Downsample if requested
    if args.downsample < 1.0:
        n_samples = int(len(points) * args.downsample)
        indices = np.random.choice(len(points), n_samples, replace=False)
        points = points[indices]
        colors = colors[indices]
        print(f"Downsampled to {len(points)} points")
    
    # Create figure with 3D subplot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot point cloud
    print("Rendering point cloud...")
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
              c=colors, s=0.1, alpha=0.6)
    
    # Set labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'Point Cloud Viewer - {len(points)} points')
    
    # Set equal aspect ratio
    max_range = np.array([points[:, 0].max() - points[:, 0].min(),
                          points[:, 1].max() - points[:, 1].min(),
                          points[:, 2].max() - points[:, 2].min()]).max() / 2.0
    mid_x = (points[:, 0].max() + points[:, 0].min()) * 0.5
    mid_y = (points[:, 1].max() + points[:, 1].min()) * 0.5
    mid_z = (points[:, 2].max() + points[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    print("\nControls:")
    print("  - Mouse: Rotate view")
    print("  - Scroll: Zoom")
    print("  - Close window to exit")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()

