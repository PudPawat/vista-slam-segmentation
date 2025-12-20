#!/usr/bin/env python3
"""
Create a virtual object map from SLAM object mapping results.
Groups objects by class and attributes, creates representative points,
and generates a simplified map with only object locations.
"""

import numpy as np
import os
import argparse
from typing import List, Dict, Tuple
from collections import defaultdict
import rerun as rr
from vista_slam.utils.slam_utils import FontColor, print_msg

print = print_msg


class VirtualObject:
    """Represents a virtual object in the map."""
    def __init__(self, obj_id: int, class_name: str, attributes: Dict, location: np.ndarray, 
                 confidence: float, num_detections: int):
        self.obj_id = obj_id
        self.class_name = class_name
        self.attributes = attributes
        self.location = location  # [x, y, z]
        self.confidence = confidence
        self.num_detections = num_detections
    
    def __str__(self):
        """Format: '1. table wood brown location (1.0, 1.0, 1.0)'"""
        attrs = []
        if self.attributes.get('material', 'unknown') != 'unknown':
            attrs.append(self.attributes['material'])
        if self.attributes.get('color', 'unknown') != 'unknown':
            attrs.append(self.attributes['color'])
        if self.attributes.get('size', 'unknown') != 'unknown':
            attrs.append(self.attributes['size'])
        
        attr_str = ' '.join(attrs) if attrs else 'unknown'
        loc_str = f"({self.location[0]:.2f}, {self.location[1]:.2f}, {self.location[2]:.2f})"
        
        return f"{self.obj_id}. {self.class_name} {attr_str} location {loc_str}"
    
    def to_dict(self):
        """Convert to dictionary for saving."""
        return {
            'obj_id': self.obj_id,
            'class_name': self.class_name,
            'color': self.attributes.get('color', 'unknown'),
            'size': self.attributes.get('size', 'unknown'),
            'material': self.attributes.get('material', 'unknown'),
            'location': self.location.tolist(),
            'confidence': self.confidence,
            'num_detections': self.num_detections
        }


def load_object_map(object_map_path: str):
    """Load object map from NPZ file."""
    print(f"Loading object map from {object_map_path}...", color=FontColor.INFO)
    
    data = np.load(object_map_path, allow_pickle=True)
    
    # Extract data
    class_ids = data['class_ids']
    class_names = data['class_names']
    confidences = data['confidences']
    centers_3d = data['centers_3d']
    frame_indices = data['frame_indices']
    
    # Extract attributes
    colors = data.get('colors', np.array(['unknown'] * len(class_names)))
    sizes = data.get('sizes', np.array(['unknown'] * len(class_names)))
    materials = data.get('materials', np.array(['unknown'] * len(class_names)))
    descriptions = data.get('descriptions', class_names)
    
    print(f"Loaded {len(class_names)} object detections", color=FontColor.INFO)
    
    return {
        'class_ids': class_ids,
        'class_names': class_names,
        'confidences': confidences,
        'centers_3d': centers_3d,
        'frame_indices': frame_indices,
        'colors': colors,
        'sizes': sizes,
        'materials': materials,
        'descriptions': descriptions
    }


def group_objects_by_class_and_attributes(data: Dict, distance_threshold: float = 1.0) -> List[VirtualObject]:
    """
    Group objects by class and attributes, merging nearby detections.
    
    Args:
        data: Dictionary with object data
        distance_threshold: Maximum distance to merge objects (meters)
    
    Returns:
        List of VirtualObject instances
    """
    print("Grouping objects by class and attributes...", color=FontColor.INFO)
    
    class_names = data['class_names']
    centers_3d = data['centers_3d']
    confidences = data['confidences']
    colors = data['colors']
    sizes = data['sizes']
    materials = data['materials']
    frame_indices = data['frame_indices']
    
    # Group objects by (class_name, color, size, material)
    groups = defaultdict(list)
    
    for i in range(len(class_names)):
        # Create group key
        key = (
            str(class_names[i]),
            str(colors[i]),
            str(sizes[i]),
            str(materials[i])
        )
        groups[key].append(i)
    
    print(f"Found {len(groups)} unique object groups", color=FontColor.INFO)
    
    # For each group, merge nearby detections
    virtual_objects = []
    obj_id = 1
    
    for (class_name, color, size, material), indices in groups.items():
        if len(indices) == 0:
            continue
        
        # Get all centers for this group
        group_centers = centers_3d[indices]
        group_confidences = confidences[indices]
        group_frames = frame_indices[indices]
        
        # Cluster nearby detections within the group
        clusters = []
        used = set()
        
        for i, center in enumerate(group_centers):
            if i in used:
                continue
            
            # Start new cluster
            cluster = [indices[i]]
            used.add(i)
            
            # Find nearby detections
            for j, other_center in enumerate(group_centers):
                if j in used or j == i:
                    continue
                
                distance = np.linalg.norm(center - other_center)
                if distance < distance_threshold:
                    cluster.append(indices[j])
                    used.add(j)
            
            clusters.append(cluster)
        
        # Create virtual object for each cluster
        for cluster in clusters:
            if len(cluster) == 0:
                continue
            
            # Compute representative location (weighted average by confidence)
            cluster_centers = centers_3d[cluster]
            cluster_confidences = confidences[cluster]
            
            if cluster_confidences.sum() > 0:
                weights = cluster_confidences / cluster_confidences.sum()
                representative_location = np.average(cluster_centers, axis=0, weights=weights)
            else:
                representative_location = np.mean(cluster_centers, axis=0)
            
            # Average confidence
            avg_confidence = np.mean(cluster_confidences)
            
            # Create attributes dict
            attributes = {
                'color': color if color != 'unknown' else 'unknown',
                'size': size if size != 'unknown' else 'unknown',
                'material': material if material != 'unknown' else 'unknown'
            }
            
            virtual_obj = VirtualObject(
                obj_id=obj_id,
                class_name=class_name,
                attributes=attributes,
                location=representative_location,
                confidence=float(avg_confidence),
                num_detections=len(cluster)
            )
            
            virtual_objects.append(virtual_obj)
            obj_id += 1
    
    print(f"Created {len(virtual_objects)} virtual objects", color=FontColor.INFO)
    return virtual_objects


def save_object_list(virtual_objects: List[VirtualObject], output_path: str):
    """Save object list to text file with detailed attributes."""
    print(f"Saving object list to {output_path}...", color=FontColor.INFO)
    
    with open(output_path, 'w') as f:
        f.write("Virtual Object Map - Objects and Attributes\n")
        f.write("=" * 100 + "\n\n")
        
        for obj in virtual_objects:
            # Format: "1. table wood brown location (1.0, 1.0, 1.0)"
            attrs = []
            if obj.attributes.get('material', 'unknown') != 'unknown':
                attrs.append(obj.attributes['material'])
            if obj.attributes.get('color', 'unknown') != 'unknown':
                attrs.append(obj.attributes['color'])
            if obj.attributes.get('size', 'unknown') != 'unknown':
                attrs.append(obj.attributes['size'])
            
            attr_str = ' '.join(attrs) if attrs else 'unknown attributes'
            loc_str = f"({obj.location[0]:.2f}, {obj.location[1]:.2f}, {obj.location[2]:.2f})"
            
            f.write(f"{obj.obj_id}. {obj.class_name} {attr_str} location {loc_str}\n")
            
            # Add detailed attributes on next line (optional, commented out for cleaner format)
            # f.write(f"   - Material: {obj.attributes.get('material', 'unknown')}\n")
            # f.write(f"   - Color: {obj.attributes.get('color', 'unknown')}\n")
            # f.write(f"   - Size: {obj.attributes.get('size', 'unknown')}\n")
            # f.write(f"   - Confidence: {obj.confidence:.3f}\n")
            # f.write(f"   - Detections: {obj.num_detections}\n")
            # f.write("\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write(f"Total objects: {len(virtual_objects)}\n")
        f.write("=" * 100 + "\n")
    
    print(f"Saved {len(virtual_objects)} objects to {output_path}", color=FontColor.INFO)


def save_object_list_json(virtual_objects: List[VirtualObject], output_path: str):
    """Save object list to JSON file."""
    import json
    
    print(f"Saving object list (JSON) to {output_path}...", color=FontColor.INFO)
    
    objects_dict = [obj.to_dict() for obj in virtual_objects]
    
    with open(output_path, 'w') as f:
        json.dump({
            'total_objects': len(virtual_objects),
            'objects': objects_dict
        }, f, indent=2)
    
    print(f"Saved JSON to {output_path}", color=FontColor.INFO)


def visualize_virtual_map(virtual_objects: List[VirtualObject], output_path: str = None):
    """
    Visualize virtual object map in Rerun.
    Only shows object points, not the full SLAM point cloud.
    """
    print("Creating virtual map visualization...", color=FontColor.INFO)
    
    if output_path:
        rr.init("Virtual Object Map", spawn=False)
        rr.save(output_path)
        print(f"Saving visualization to {output_path}...", color=FontColor.INFO)
    else:
        rr.init("Virtual Object Map", spawn=True)
    
    rr.log("/world", rr.Transform3D())
    rr.log("/world/objects", rr.Transform3D())
    
    # Group objects by class for color coding
    import random
    random.seed(42)
    class_colors = {}
    
    for obj in virtual_objects:
        if obj.class_name not in class_colors:
            color = [random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)]
            class_colors[obj.class_name] = color
    
    # Log each object
    for obj in virtual_objects:
        obj_topic = f"/world/objects/{obj.class_name}_{obj.obj_id}"
        
        # Log object location (single point)
        rr.log(
            obj_topic + "/location",
            rr.Points3D(
                positions=[obj.location],
                colors=[class_colors[obj.class_name]],
                radii=0.1  # Larger radius to make it visible
            )
        )
        
        # Log text label with attributes
        attrs = []
        if obj.attributes.get('material', 'unknown') != 'unknown':
            attrs.append(f"Material: {obj.attributes['material']}")
        if obj.attributes.get('color', 'unknown') != 'unknown':
            attrs.append(f"Color: {obj.attributes['color']}")
        if obj.attributes.get('size', 'unknown') != 'unknown':
            attrs.append(f"Size: {obj.attributes['size']}")
        
        label_text = f"{obj.class_name} (#{obj.obj_id})\n"
        label_text += f"Location: ({obj.location[0]:.2f}, {obj.location[1]:.2f}, {obj.location[2]:.2f})\n"
        if attrs:
            label_text += "\n".join(attrs)
        label_text += f"\nDetections: {obj.num_detections}"
        
        rr.log(
            obj_topic + "/label",
            rr.TextLog(
                label_text,
                level=rr.TextLogLevel.INFO
            )
        )
    
    print("Virtual map visualization ready.", color=FontColor.INFO)
    if output_path:
        print(f"Recording saved to {output_path}", color=FontColor.INFO)


def generate_statistics(virtual_objects: List[VirtualObject]) -> Dict:
    """Generate statistics about virtual objects."""
    from collections import Counter
    
    stats = {
        'total_objects': len(virtual_objects),
        'total_detections': sum(obj.num_detections for obj in virtual_objects),
        'avg_confidence': np.mean([obj.confidence for obj in virtual_objects]) if virtual_objects else 0.0,
        'class_counts': Counter(obj.class_name for obj in virtual_objects),
        'material_counts': Counter(obj.attributes.get('material', 'unknown') for obj in virtual_objects),
        'color_counts': Counter(obj.attributes.get('color', 'unknown') for obj in virtual_objects),
        'size_counts': Counter(obj.attributes.get('size', 'unknown') for obj in virtual_objects),
    }
    
    # Spatial statistics
    if virtual_objects:
        locations = np.array([obj.location for obj in virtual_objects])
        stats['spatial'] = {
            'min': locations.min(axis=0).tolist(),
            'max': locations.max(axis=0).tolist(),
            'mean': locations.mean(axis=0).tolist(),
            'std': locations.std(axis=0).tolist(),
        }
    else:
        stats['spatial'] = None
    
    return stats


def save_statistics(virtual_objects: List[VirtualObject], output_path: str):
    """Save statistics report to text file."""
    print(f"Generating statistics report...", color=FontColor.INFO)
    
    stats = generate_statistics(virtual_objects)
    
    with open(output_path, 'w') as f:
        f.write("Virtual Object Map - Statistics Report\n")
        f.write("=" * 100 + "\n\n")
        
        # Overall statistics
        f.write("OVERALL STATISTICS\n")
        f.write("-" * 100 + "\n")
        f.write(f"Total Objects: {stats['total_objects']}\n")
        f.write(f"Total Detections: {stats['total_detections']}\n")
        f.write(f"Average Confidence: {stats['avg_confidence']:.3f}\n")
        f.write("\n")
        
        # Class distribution
        f.write("OBJECT CLASS DISTRIBUTION\n")
        f.write("-" * 100 + "\n")
        for class_name, count in stats['class_counts'].most_common():
            percentage = (count / stats['total_objects'] * 100) if stats['total_objects'] > 0 else 0
            f.write(f"  {class_name:30s}: {count:4d} ({percentage:5.1f}%)\n")
        f.write("\n")
        
        # Material distribution
        f.write("MATERIAL DISTRIBUTION\n")
        f.write("-" * 100 + "\n")
        for material, count in stats['material_counts'].most_common():
            if material != 'unknown':
                percentage = (count / stats['total_objects'] * 100) if stats['total_objects'] > 0 else 0
                f.write(f"  {material:30s}: {count:4d} ({percentage:5.1f}%)\n")
        f.write("\n")
        
        # Color distribution
        f.write("COLOR DISTRIBUTION\n")
        f.write("-" * 100 + "\n")
        for color, count in stats['color_counts'].most_common():
            if color != 'unknown':
                percentage = (count / stats['total_objects'] * 100) if stats['total_objects'] > 0 else 0
                f.write(f"  {color:30s}: {count:4d} ({percentage:5.1f}%)\n")
        f.write("\n")
        
        # Size distribution
        f.write("SIZE DISTRIBUTION\n")
        f.write("-" * 100 + "\n")
        for size, count in stats['size_counts'].most_common():
            if size != 'unknown':
                percentage = (count / stats['total_objects'] * 100) if stats['total_objects'] > 0 else 0
                f.write(f"  {size:30s}: {count:4d} ({percentage:5.1f}%)\n")
        f.write("\n")
        
        # Spatial statistics
        if stats['spatial']:
            f.write("SPATIAL STATISTICS\n")
            f.write("-" * 100 + "\n")
            f.write(f"  X-axis - Min: {stats['spatial']['min'][0]:.2f}, Max: {stats['spatial']['max'][0]:.2f}, "
                   f"Mean: {stats['spatial']['mean'][0]:.2f}, Std: {stats['spatial']['std'][0]:.2f}\n")
            f.write(f"  Y-axis - Min: {stats['spatial']['min'][1]:.2f}, Max: {stats['spatial']['max'][1]:.2f}, "
                   f"Mean: {stats['spatial']['mean'][1]:.2f}, Std: {stats['spatial']['std'][1]:.2f}\n")
            f.write(f"  Z-axis - Min: {stats['spatial']['min'][2]:.2f}, Max: {stats['spatial']['max'][2]:.2f}, "
                   f"Mean: {stats['spatial']['mean'][2]:.2f}, Std: {stats['spatial']['std'][2]:.2f}\n")
            f.write("\n")
        
        f.write("=" * 100 + "\n")
    
    print(f"Statistics saved to {output_path}", color=FontColor.INFO)


def save_statistics_json(virtual_objects: List[VirtualObject], output_path: str):
    """Save statistics to JSON file."""
    import json
    
    stats = generate_statistics(virtual_objects)
    
    # Convert Counter objects to dicts for JSON serialization
    stats_json = {
        'total_objects': stats['total_objects'],
        'total_detections': stats['total_detections'],
        'avg_confidence': float(stats['avg_confidence']),
        'class_counts': dict(stats['class_counts']),
        'material_counts': dict(stats['material_counts']),
        'color_counts': dict(stats['color_counts']),
        'size_counts': dict(stats['size_counts']),
        'spatial': stats['spatial']
    }
    
    with open(output_path, 'w') as f:
        json.dump(stats_json, f, indent=2)
    
    print(f"Statistics (JSON) saved to {output_path}", color=FontColor.INFO)


def print_object_list(virtual_objects: List[VirtualObject]):
    """Print object list to console."""
    print("\n" + "=" * 80, color=FontColor.INFO)
    print("Virtual Object Map", color=FontColor.INFO)
    print("=" * 80, color=FontColor.INFO)
    print()
    
    for obj in virtual_objects:
        print(f"  {obj}", color=FontColor.INFO)
    
    print()
    print("=" * 80, color=FontColor.INFO)
    print(f"Total objects: {len(virtual_objects)}", color=FontColor.INFO)
    print("=" * 80 + "\n", color=FontColor.INFO)


def main():
    parser = argparse.ArgumentParser(
        description="Create virtual object map from SLAM object mapping results"
    )
    parser.add_argument("--input", type=str, 
                       default="output/slam_results/objects_yolo_world/object_map.npz",
                       help="Path to object_map.npz file")
    parser.add_argument("--output", type=str, default=None,
                       help="Output folder (default: same as input folder)")
    parser.add_argument("--distance_threshold", type=float, default=1.0,
                       help="Maximum distance to merge objects (meters, default: 1.0)")
    parser.add_argument("--vis", action="store_true",
                       help="Show live visualization")
    parser.add_argument("--vis_save", action="store_true",
                       help="Save visualization recording")
    parser.add_argument("--print", action="store_true",
                       help="Print object list to console")
    
    args = parser.parse_args()
    
    # Set output folder
    if args.output is None:
        args.output = os.path.dirname(args.input)
    os.makedirs(args.output, exist_ok=True)
    
    # Load object map
    data = load_object_map(args.input)
    
    # Group objects
    virtual_objects = group_objects_by_class_and_attributes(
        data, 
        distance_threshold=args.distance_threshold
    )
    
    # Sort by object ID
    virtual_objects.sort(key=lambda x: x.obj_id)
    
    # Print to console if requested
    if args.print:
        print_object_list(virtual_objects)
    
    # Save object list
    list_path = os.path.join(args.output, "virtual_object_list.txt")
    save_object_list(virtual_objects, list_path)
    
    # Save JSON
    json_path = os.path.join(args.output, "virtual_object_list.json")
    save_object_list_json(virtual_objects, json_path)
    
    # Save statistics
    stats_path = os.path.join(args.output, "virtual_object_statistics.txt")
    save_statistics(virtual_objects, stats_path)
    
    # Save statistics JSON
    stats_json_path = os.path.join(args.output, "virtual_object_statistics.json")
    save_statistics_json(virtual_objects, stats_json_path)
    
    # Visualize
    if args.vis or args.vis_save:
        vis_path = os.path.join(args.output, "virtual_map_recording.rrd") if args.vis_save else None
        visualize_virtual_map(virtual_objects, vis_path)
    
    print("Done!", color=FontColor.INFO)
    print(f"Output saved to: {args.output}", color=FontColor.INFO)
    print(f"  - Object list (TXT): {list_path}", color=FontColor.INFO)
    print(f"  - Object list (JSON): {json_path}", color=FontColor.INFO)
    print(f"  - Statistics (TXT): {stats_path}", color=FontColor.INFO)
    print(f"  - Statistics (JSON): {stats_json_path}", color=FontColor.INFO)


if __name__ == "__main__":
    main()

