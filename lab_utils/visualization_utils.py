"""
2D Visualization Utilities

This module contains functions for visualizing detection results.
"""

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from typing import List, Dict


def visualize_2d_detections(image: Image.Image, 
                           detections: List[Dict], 
                           save_path: str = None,
                           show_plot: bool = True) -> None:
    """Visualize 2D detection results on the image."""
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image)
    
    ax.set_xlim(0, image.size[0])  # width
    ax.set_ylim(image.size[1], 0)  # height (inverted for image coordinates)
    
    unique_labels = list(set(d['label'] for d in detections))
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
    color_map = {label: color for label, color in zip(unique_labels, colors)}
    
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        w, h = x2 - x1, y2 - y1
        
        rect = patches.Rectangle(
            (x1, y1), w, h, 
            linewidth=2,
            edgecolor=color_map[det['label']],
            facecolor='none'
        )
        ax.add_patch(rect)
        
        ax.text(
            x1, y1-5, 
            f"{det['label']} ({det['score']:.2f})",
            bbox=dict(boxstyle="round,pad=0.3", 
                     facecolor=color_map[det['label']], 
                     alpha=0.7),
            fontsize=10, color='white', weight='bold'
        )
    
    ax.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show_plot:
        plt.show()
    else:
        plt.close()

def visualize_sam_proposals_grid(image: Image.Image, 
                                 proposals: List[Dict],
                                 x_points: np.ndarray,
                                 y_points: np.ndarray,
                                 save_path: str = None):
    """
    Visualize SAM proposals with the grid points overlaid.
    
    Args:
        image: Original RGB image
        proposals: List of proposal dicts with 'mask', 'point', 'confidence'
        x_points: X coordinates of grid points
        y_points: Y coordinates of grid points
        save_path: Optional path to save the visualization
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    img_array = np.array(image)
    
    # 1. Original image with grid points
    axes[0].imshow(img_array)
    axes[0].set_title(f'Grid Points ({len(x_points)}x{len(y_points)})', fontsize=14)
    
    # Plot all grid points
    for x in x_points:
        for y in y_points:
            axes[0].plot(x, y, 'ro', markersize=8, alpha=0.6)
    
    # Highlight points that generated proposals
    for proposal in proposals:
        px, py = proposal['point']
        axes[0].plot(px, py, 'go', markersize=12, markeredgewidth=2, 
                    markeredgecolor='yellow', alpha=0.8)
    
    axes[0].axis('off')
    axes[0].legend(['All grid points', 'Generated proposals'], loc='upper right')
    
    # 2. Segmentation masks overlay
    axes[1].imshow(img_array)
    axes[1].set_title(f'Segmentation Masks ({len(proposals)} objects)', fontsize=14)
    
    # Create colored overlay
    overlay = np.zeros_like(img_array, dtype=np.float32)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(proposals)))
    
    for idx, proposal in enumerate(proposals):
        mask = proposal['mask']
        color = colors[idx][:3]
        
        # Apply mask with transparency
        for c in range(3):
            overlay[:, :, c][mask] = color[c] * 255
    
    # Blend overlay with original image
    blended = img_array.astype(np.float32) * 0.5 + overlay * 0.5
    axes[1].imshow(blended.astype(np.uint8))
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()
    
    # Print statistics
    print(f"\n{'='*60}")
    print(f"SAM PROPOSAL STATISTICS")
    print(f"{'='*60}")
    print(f"Grid size: {len(x_points)} x {len(y_points)} = {len(x_points)*len(y_points)} points")
    print(f"Proposals generated: {len(proposals)}")
    print(f"Success rate: {len(proposals)/(len(x_points)*len(y_points))*100:.1f}%")
    
    if proposals:
        areas = [p['area'] for p in proposals]
        confidences = [p['confidence'] for p in proposals]
        print(f"\nArea range: {min(areas)} - {max(areas)} pixels")
        print(f"Mean area: {np.mean(areas):.0f} pixels")
        print(f"Confidence range: {min(confidences):.3f} - {max(confidences):.3f}")
        print(f"Mean confidence: {np.mean(confidences):.3f}")
    print(f"{'='*60}\n")

    # Debug: Visualize SAM segments to see what's being detected
def visualize_sam_segments(frame_results, frame_idx=0, max_objects=16):
    """
    Visualize what SAM is actually detecting in a frame.
    This helps diagnose why CLIP scores are low.
    """
    import math
    from matplotlib import patches
    
    if not frame_results or frame_idx >= len(frame_results):
        print(f"❌ Frame {frame_idx} not available")
        return
    
    result = frame_results[frame_idx]
    frame_data = result['frame_data']
    
    # Load the RGB image
    rgb_image = Image.open(frame_data['rgb_path']).convert("RGB")
    rgb_array = np.array(rgb_image)
    
    num_objects = min(len(result['objects']), max_objects)
    if num_objects == 0:
        print("❌ No objects detected in this frame")
        return
    
    # Calculate grid layout
    cols = 4
    rows = math.ceil(num_objects / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows*4))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    print(f"📸 Frame {frame_idx} ({result['frame_name']}): Showing {num_objects} detected segments")
    
    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        
        if idx < num_objects:
            obj = result['objects'][idx]
            
            # Reconstruct the cropped region
            # Find bounding box from centroid and bbox_3d (we'll approximate from the mask)
            # For visualization, we'll just show the RGB image
            ax.imshow(rgb_array)
            ax.set_title(f"Obj {idx}\nArea: {obj['area_px']} px\nConf: {obj['confidence']:.2f}", 
                        fontsize=9)
            
            # We don't have the mask stored, so we can only show object info
            # Let's show the 3D bbox projection
            points_2d = project_points(frame_data['camera_intrinsics'], obj['bbox_3d'],camera_pose=frame_data['camera_pose'])
            if points_2d:
                xs, ys = zip(*points_2d)
                x0, x1 = int(min(xs)), int(max(xs))
                y0, y1 = int(min(ys)), int(max(ys))
                rect = patches.Rectangle((x0, y0), x1-x0, y1-y0, 
                                         linewidth=2, edgecolor='red', facecolor='none')
                ax.add_patch(rect)
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return rgb_image

# Visualize what SAM detected

# Debug: Show actual CLIP crops with similarity scores
def visualize_clip_crops_with_scores(frame_results, query="pillow", frame_idx=15, max_objects=16):
    """
    Show the actual image crops that CLIP is analyzing, along with similarity scores.
    This reveals why CLIP scores are low (bad crops, partial objects, etc.)
    """
    import math
    
    if not frame_results or frame_idx >= len(frame_results):
        print(f"❌ Frame {frame_idx} not available")
        return
    
    result = frame_results[frame_idx]
    frame_data = result['frame_data']
    
    # Load RGB image
    rgb_image = Image.open(frame_data['rgb_path']).convert("RGB")
    rgb_array = np.array(rgb_image)
    
    # Load CLIP model
    clip_model, clip_processor, device = load_clip_model()
    
    # Get text features for query
    text_inputs = clip_processor(text=[query], return_tensors="pt").to(device)
    with torch.no_grad():
        text_features = clip_model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    text_features_np = text_features.cpu().numpy().squeeze()
    
    # Calculate similarities and prepare visualization
    num_objects = min(len(result['objects']), max_objects)
    if num_objects == 0:
        print("❌ No objects detected in this frame")
        return
    
    cols = 4
    rows = math.ceil(num_objects / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows*4))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    print(f"\n📊 CLIP Crop Analysis for '{query}' in Frame {frame_idx}")
    print(f"{'='*60}")
    
    best_score = -1
    best_idx = -1
    
    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        
        if idx < num_objects:
            obj = result['objects'][idx]
            
            # Get CLIP similarity
            if obj['clip_features'] is not None:
                sim = float(np.dot(obj['clip_features'], text_features_np))
                
                if sim > best_score:
                    best_score = sim
                    best_idx = idx
                
                # Reconstruct the crop (approximate from 3D bbox projection)
                points_2d = project_points(frame_data['camera_intrinsics'], obj['bbox_3d'],camera_pose=frame_data['camera_pose'])
                if points_2d:
                    xs, ys = zip(*points_2d)
                    x0, x1 = max(0, int(min(xs))), min(rgb_array.shape[1], int(max(xs)))
                    y0, y1 = max(0, int(min(ys))), min(rgb_array.shape[0], int(max(ys)))
                    
                    # Show the crop
                    crop = rgb_array[y0:y1, x0:x1]
                    if crop.size > 0:
                        ax.imshow(crop)
                        color = 'green' if sim > 0.3 else 'orange' if sim > 0.2 else 'red'
                        ax.set_title(f"Obj {idx}\nCLIP: {sim:.3f}\n{x1-x0}x{y1-y0}px", 
                                    fontsize=10, color=color, weight='bold')
                        ax.axis('off')
                    else:
                        ax.text(0.5, 0.5, f"Obj {idx}\nEmpty crop\nSim: {sim:.3f}", 
                               ha='center', va='center', transform=ax.transAxes)
                        ax.axis('off')
                else:
                    ax.text(0.5, 0.5, f"Obj {idx}\nNo projection\nSim: {sim:.3f}", 
                           ha='center', va='center', transform=ax.transAxes)
                    ax.axis('off')
            else:
                ax.text(0.5, 0.5, f"Obj {idx}\nNo CLIP features", 
                       ha='center', va='center', transform=ax.transAxes)
                ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n✅ Best match: Object {best_idx} with score {best_score:.3f}")
    print(f"⚠️  All scores are low (< 0.3)? Possible issues:")
    print(f"   • SAM is segmenting background instead of objects")
    print(f"   • Object crops are too small or partial")
    print(f"   • Query '{query}' doesn't match visual content")
    print(f"   • Need to lower SAM confidence threshold or adjust grid")

# Run the diagnostic



