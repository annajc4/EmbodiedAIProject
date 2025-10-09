import numpy as np
from model_loaders import load_clip

def project_points(K, points_3d, camera_pose=None):
    """
    Project 3D points to 2D for visualization.
    
    Args:
        K: 3x3 camera intrinsic matrix
        points_3d: 3D bounding box [[min_xyz], [max_xyz]] or Nx3 array of points
        camera_pose: 4x4 camera pose matrix (cam→world transform)
    
    Returns:
        List of (u, v) pixel coordinates for points in front of camera
    """
    # Convert bbox format [[min], [max]] to 8 corners
    if isinstance(points_3d, np.ndarray) and points_3d.shape == (2, 3):
        min_pt, max_pt = points_3d[0], points_3d[1]
        corners = np.array([
            [min_pt[0], min_pt[1], min_pt[2]],  # 0: min corner
            [max_pt[0], min_pt[1], min_pt[2]],  # 1
            [min_pt[0], max_pt[1], min_pt[2]],  # 2
            [max_pt[0], max_pt[1], min_pt[2]],  # 3
            [min_pt[0], min_pt[1], max_pt[2]],  # 4
            [max_pt[0], min_pt[1], max_pt[2]],  # 5
            [min_pt[0], max_pt[1], max_pt[2]],  # 6
            [max_pt[0], max_pt[1], max_pt[2]],  # 7: max corner
        ])
        points_3d = corners
    
    # ✅ KEY FIX: Transform world → camera if pose provided
    if camera_pose is not None:
        try:
            # Camera pose is cam→world, so invert to get world→cam
            pose_world_to_cam = np.linalg.inv(camera_pose)
            
            # Transform points: world → camera coordinates
            pts_homogeneous = np.concatenate([points_3d, np.ones((points_3d.shape[0], 1))], axis=-1).T  # [4, N]
            pts_cam_h = pose_world_to_cam @ pts_homogeneous  # [4, N]
            points_3d = pts_cam_h[:3].T  # [N, 3] - back to 3D coords
        except np.linalg.LinAlgError:
            print("⚠️  Warning: Singular camera pose matrix")
            pass
    
    # Project to image plane
    uv_coords = []
    for pt in points_3d:
        X, Y, Z = pt
        # Now Z is in camera space, so Z > 0 means "in front of camera"
        if Z > 0.01:  # Small epsilon to avoid numerical issues
            uv = K @ np.array([X, Y, Z])
            u = uv[0] / uv[2]
            v = uv[1] / uv[2]
            uv_coords.append((u, v))
    
    return uv_coords


# Add this debug function to test projection
def debug_projection_consistency(frame_results, frame_idx=0):
    """Test if 3D→2D projection is working correctly"""
    result = frame_results[frame_idx]
    frame_data = result['frame_data']
    
    print(f"🔍 DEBUG: Frame {frame_idx} projection test")
    
    for i, obj in enumerate(result['objects'][:3]):  # Test first 3 objects
        bbox_3d = obj['bbox_3d']
        centroid = obj['centroid']
        
        # Test projection
        points_2d = project_points(
            frame_data['camera_intrinsics'], 
            bbox_3d, 
            camera_pose=frame_data['camera_pose']
        )
        
        print(f"  Object {i}:")
        print(f"    3D centroid: {centroid}")
        print(f"    3D bbox: {bbox_3d[0]} → {bbox_3d[1]}")
        print(f"    2D points: {len(points_2d)} projected")
        
        if len(points_2d) == 0:
            print(f"    ❌ NO 2D POINTS - object behind camera or projection failed")
        else:
            xs, ys = zip(*points_2d)
            print(f"    2D bounds: x=[{min(xs):.1f}, {max(xs):.1f}], y=[{min(ys):.1f}, {max(ys):.1f}]")

# Complete tracking diagnostic
def diagnose_tracking_failure(frame_results, query="pillow"):
    """Comprehensive tracking failure diagnosis"""
    print("🔍 TRACKING FAILURE DIAGNOSIS")
    print("="*50)
    
    # Test 1: Object detection consistency
    print("\n1. OBJECT DETECTION CONSISTENCY:")
    for i in range(min(5, len(frame_results))):
        result = frame_results[i]
        print(f"   Frame {i}: {len(result['objects'])} objects detected")
    
    # Test 2: Feature similarity between consecutive frames
    print("\n2. FEATURE SIMILARITY TEST:")
    if len(frame_results) >= 2:
        obj1 = frame_results[0]['objects'][0] if frame_results[0]['objects'] else None
        obj2 = frame_results[1]['objects'][0] if frame_results[1]['objects'] else None
        
        if obj1 and obj2:
            sim = np.dot(obj1['features'], obj2['features']) / (
                np.linalg.norm(obj1['features']) * np.linalg.norm(obj2['features'])
            )
            print(f"   Frame 0→1 DINO similarity: {sim:.3f}")
            
            distance = np.linalg.norm(obj1['centroid'] - obj2['centroid'])
            print(f"   Frame 0→1 centroid distance: {distance:.3f}m")
    
    # Test 3: Projection validation
    print("\n3. PROJECTION VALIDATION:")
    debug_projection_consistency(frame_results, frame_idx=0)
    
    # Test 4: Configuration check
    print("\n4. CONFIGURATION CHECK:")
    tracking_config = config.TRACKING_CONFIG
    print(f"   moving_target: {tracking_config['moving_target']}")
    print(f"   similarity_threshold: {tracking_config['similarity_threshold']}")
    print(f"   max_movement_per_frame: {tracking_config['max_movement_per_frame']}")
    print(f"   spatial_method: {tracking_config['spatial_method']}")


def debug_clip_tracking(
    frame_results,
    config,
    query="pillow",
    verbose=True,
):
    """
    Prints per-frame diagnostics with the SAME score formula as in your notebook:
      score = dino_weight*DINO_sim (+ clip_weight*CLIP_sim) + spatial_weight*Spatial_sim
    using:
      - spatial_method: 'centroid' (exp(-dist*2.0)) or 'iou'
      - max_movement_per_frame (meters)
      - similarity_threshold (for the score)
      - confidence_threshold (for obj['confidence'])

    Assumes each frame result:
      result['objects'] -> list of dicts with keys:
        - 'features'          (DINO vector)
        - 'clip_features'     (CLIP image vector)  [optional]
        - 'centroid'          (3,)
        - 'bbox_3d'           (2,3) or (8,3)       [min/max or 8 corners; we treat (2,3) as AABB]
        - 'confidence'        float in [0,1]       [optional]
    """
    import numpy as np
    import torch

    # ---- config pulls (mirror notebook) ----
    TC = config.TRACKING_CONFIG
    similarity_threshold   = TC.get('similarity_threshold', 0.6)
    confidence_threshold   = TC.get('confidence_threshold', 0.8)
    use_clip_tracking      = TC.get('use_clip_tracking', False)
    spatial_method         = TC.get('spatial_method', 'centroid')
    max_move               = TC.get('max_movement_per_frame', 1.0)
    dino_weight            = TC.get('dino_weight', 0.7)
    clip_weight            = TC.get('clip_weight', 0.25 if use_clip_tracking else 0.0)

    # sanity: compute spatial weight the same way as notebook
    if use_clip_tracking:
        spatial_weight = 1.0 - dino_weight - clip_weight
    else:
        spatial_weight = 1.0 - dino_weight

    # ---- Helper: 3D IoU for AABB [min,max] boxes (matches your _bbox3d_iou fallback) ----
    def _aabb_from_bbox(bbox):
        bbox = np.asarray(bbox, float)
        if bbox.shape == (2,3):
            mn, mx = bbox[0], bbox[1]
        elif bbox.shape == (8,3):
            mn, mx = bbox.min(axis=0), bbox.max(axis=0)
        else:
            raise ValueError("bbox_3d must be (2,3) or (8,3)")
        return mn, mx

    def _iou3d_aabb(b1, b2):
        mn1, mx1 = _aabb_from_bbox(b1); mn2, mx2 = _aabb_from_bbox(b2)
        inter_min = np.maximum(mn1, mn2)
        inter_max = np.minimum(mx1, mx2)
        d = np.maximum(0.0, inter_max - inter_min)
        vI = d[0]*d[1]*d[2]
        v1 = np.prod(np.maximum(0.0, mx1 - mn1))
        v2 = np.prod(np.maximum(0.0, mx2 - mn2))
        if v1 <= 0 or v2 <= 0: 
            return 0.0
        return float(vI / (v1 + v2 - vI + 1e-8))

    # ---- CLIP text features (only if needed) ----
    clip_model = clip_processor = device = text_features_np = None
    if use_clip_tracking:
        clip_model, clip_processor, device = load_clip_model()
        text_inputs = clip_processor(text=[query], return_tensors="pt").to(device)
        with torch.no_grad():
            text_features = clip_model.get_text_features(**text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features_np = text_features.cpu().numpy().squeeze()

    # ---- Walk frames; compare each frame’s best object to prev/next to compute score ----
    # We'll pick the best CLIP match per frame (as before), then compute DINO+spatial(+CLIP) score
    # against the previous/next best to show the gating math the tracker uses.
    best_matches = []
    for frame_idx, result in enumerate(frame_results):
        best_idx = None
        best_clip_sim = -1.0
        best_obj = None

        for o_idx, obj in enumerate(result.get('objects', [])):
            cf = obj.get('clip_features')
            if use_clip_tracking and cf is not None:
                v = np.asarray(cf, np.float32)
                v = v / (np.linalg.norm(v) + 1e-8)
                sim_clip = float(np.dot(v, text_features_np))
            else:
                # if CLIP disabled, just pick the first available as "candidate" by DINO strength later
                sim_clip = 0.0

            if (use_clip_tracking and sim_clip > best_clip_sim) or (not use_clip_tracking and best_idx is None):
                best_clip_sim = sim_clip
                best_idx = o_idx
                best_obj = obj

        best_matches.append({
            "frame_idx": frame_idx,
            "obj_idx": best_idx,
            "obj": best_obj,
            "clip_sim_to_text": best_clip_sim if use_clip_tracking else None,
        })

    # ---- Print diagnostics using the SAME scoring as in your tracker ----
    for i, match in enumerate(best_matches):
        obj = match["obj"]
        if obj is None:
            print(f"Frame {i}: No candidate object.")
            continue

        centroid = np.asarray(obj.get('centroid'), np.float32)
        bbox = obj.get('bbox_3d')
        f_cur = np.asarray(obj.get('features'), np.float32)
        f_cur = f_cur / (np.linalg.norm(f_cur) + 1e-8)

        # choose a neighbor frame to compute DINO+spatial against (prev preferred, else next)
        neighbor = None
        neighbor_dir = None
        if i > 0 and best_matches[i-1]["obj"] is not None:
            neighbor = best_matches[i-1]["obj"]; neighbor_dir = "prev"
        elif i < len(best_matches)-1 and best_matches[i+1]["obj"] is not None:
            neighbor = best_matches[i+1]["obj"]; neighbor_dir = "next"

        if neighbor is not None:
            centroid_n = np.asarray(neighbor.get('centroid'), np.float32)
            bbox_n = neighbor.get('bbox_3d')
            f_n = np.asarray(neighbor.get('features'), np.float32)
            f_n = f_n / (np.linalg.norm(f_n) + 1e-8)

            # distance gate (max_movement_per_frame)
            distance = float(np.linalg.norm(centroid - centroid_n))
            if distance > max_move:
                sim_spatial = 0.0
                # (your tracker would "continue"; here we still print)
                dist_ok = False
            else:
                dist_ok = True
                if spatial_method == 'iou' and bbox is not None and bbox_n is not None:
                    sim_spatial = _iou3d_aabb(bbox, bbox_n)
                else:
                    # centroid method: exponential decay EXACTLY as in notebook
                    sim_spatial = float(np.exp(-distance * 2.0))

            # DINO cosine sim
            sim_dino = float(np.dot(f_cur, f_n))

            # CLIP term: (text ⋅ image) for current obj if enabled
            if use_clip_tracking and obj.get('clip_features') is not None:
                v = np.asarray(obj['clip_features'], np.float32)
                v = v / (np.linalg.norm(v) + 1e-8)
                sim_clip = float(np.dot(v, text_features_np))
            else:
                sim_clip = None

            # Weighted score, exactly like your tracker
            if use_clip_tracking and sim_clip is not None:
                score = dino_weight * sim_dino + clip_weight * sim_clip + spatial_weight * sim_spatial
            else:
                score = dino_weight * sim_dino + spatial_weight * sim_spatial

        else:
            # No neighbor to compare; we can still show CLIP-to-text and confidence
            distance = float('nan')
            sim_spatial = float('nan')
            sim_dino = float('nan')
            sim_clip = match["clip_sim_to_text"] if use_clip_tracking else None
            # Score undefined without neighbor context; set to NaN
            score = float('nan')
            dist_ok = True

        # Threshold decisions (mirror your gates)
        pass_similarity = (score >= similarity_threshold) if np.isfinite(score) else False
        pass_confidence = (score >= confidence_threshold)
        pass_both = pass_similarity and pass_confidence

        # ---- Pretty print ----
        print(f"\n=== Frame {i} ===")
        print(f"  Object {match['obj_idx']}")
        if use_clip_tracking:
            print(f"  CLIP(text·image): { (sim_clip if sim_clip is not None else match['clip_sim_to_text']):.3f}")
        print(f"  DINO cosine:      {sim_dino if np.isfinite(sim_dino) else float('nan'):.3f}")
        print(f"  Spatial ({spatial_method}): {sim_spatial if np.isfinite(sim_spatial) else float('nan'):.3f}"
              + ("" if dist_ok else f"   [distance {distance:.3f} > max {max_move:.3f}]"))
        print(f"  Score (weights dino={dino_weight:.2f}"
              + (f", clip={clip_weight:.2f}" if use_clip_tracking else "")
              + f", spatial={spatial_weight:.2f}): {score if np.isfinite(score) else float('nan'):.3f}")
        print(f"  Confidence:       {score:.3f} | thresh={confidence_threshold:.3f} -> {'PASS' if pass_confidence else 'FAIL'}")
        print(f"  Similarity gate:  thresh={similarity_threshold:.3f} -> {'PASS' if pass_similarity else 'FAIL'}")
        print(f"score is {score}!!")
        print(f"  → Combined gate:  {'PASS' if pass_both else 'FAIL'}")
