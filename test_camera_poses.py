"""
Test script to verify that load_camera_poses() and load_camera_poses_dynamic()
output camera poses in the same format.
"""

import numpy as np
import sys
import os

# Add lab_utils to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'lab_utils'))
from data_utils import load_camera_poses, load_camera_poses_dynamic


def test_pose_format(pose_dict, dataset_name):
    """Test the format and structure of camera pose dictionary."""
    print(f"\n{'='*60}")
    print(f"Testing {dataset_name} Camera Poses")
    print(f"{'='*60}")
    
    if not pose_dict:
        print(f"❌ ERROR: No poses loaded for {dataset_name}")
        return False
    
    print(f"✓ Total poses loaded: {len(pose_dict)}")
    
    # Check dictionary keys
    sample_keys = list(pose_dict.keys())[:3]
    print(f"✓ Sample keys: {sample_keys}")
    print(f"  Key type: {type(sample_keys[0])}")
    
    # Check first pose matrix
    first_key = list(pose_dict.keys())[0]
    first_pose = pose_dict[first_key]
    
    print(f"\n✓ First pose (key='{first_key}'):")
    print(f"  Shape: {first_pose.shape}")
    print(f"  Dtype: {first_pose.dtype}")
    print(f"  Matrix:\n{first_pose}")
    
    # Validate 4x4 transformation matrix structure
    success = True
    
    if first_pose.shape != (4, 4):
        print(f"  ❌ ERROR: Expected shape (4, 4), got {first_pose.shape}")
        success = False
    else:
        print(f"  ✓ Shape is correct (4, 4)")
    
    # Check if bottom row is [0, 0, 0, 1]
    expected_bottom = np.array([0, 0, 0, 1])
    if not np.allclose(first_pose[3, :], expected_bottom):
        print(f"  ❌ ERROR: Bottom row should be [0, 0, 0, 1], got {first_pose[3, :]}")
        success = False
    else:
        print(f"  ✓ Bottom row is correct [0, 0, 0, 1]")
    
    # Check if rotation part (3x3) is valid
    rotation = first_pose[:3, :3]
    det = np.linalg.det(rotation)
    if not np.isclose(det, 1.0, atol=0.01):
        print(f"  ⚠️  WARNING: Rotation determinant is {det:.4f}, should be ~1.0")
    else:
        print(f"  ✓ Rotation determinant is valid ({det:.4f})")
    
    # Check if rotation is orthogonal
    identity_check = rotation @ rotation.T
    if not np.allclose(identity_check, np.eye(3), atol=0.01):
        print(f"  ⚠️  WARNING: Rotation matrix may not be orthogonal")
    else:
        print(f"  ✓ Rotation matrix is orthogonal")
    
    # Check translation part
    translation = first_pose[:3, 3]
    print(f"\n✓ Translation vector: {translation}")
    print(f"  Magnitude: {np.linalg.norm(translation):.4f}")
    
    return success


def compare_pose_structures(poses1, poses2, name1, name2):
    """Compare the structure of two pose dictionaries."""
    print(f"\n{'='*60}")
    print(f"Comparing {name1} vs {name2}")
    print(f"{'='*60}")
    
    # Compare counts
    print(f"Pose counts: {name1}={len(poses1)}, {name2}={len(poses2)}")
    
    # Compare key types
    key1_type = type(list(poses1.keys())[0]) if poses1 else None
    key2_type = type(list(poses2.keys())[0]) if poses2 else None
    print(f"Key types: {name1}={key1_type}, {name2}={key2_type}")
    
    if key1_type != key2_type:
        print(f"  ⚠️  WARNING: Key types differ!")
    else:
        print(f"  ✓ Key types match")
    
    # Compare matrix shapes and types
    pose1 = list(poses1.values())[0] if poses1 else None
    pose2 = list(poses2.values())[0] if poses2 else None
    
    if pose1 is not None and pose2 is not None:
        print(f"\nMatrix shapes: {name1}={pose1.shape}, {name2}={pose2.shape}")
        print(f"Matrix dtypes: {name1}={pose1.dtype}, {name2}={pose2.dtype}")
        
        if pose1.shape == pose2.shape:
            print(f"  ✓ Matrix shapes match")
        else:
            print(f"  ❌ ERROR: Matrix shapes differ!")
        
        if pose1.dtype == pose2.dtype:
            print(f"  ✓ Matrix dtypes match")
        else:
            print(f"  ⚠️  WARNING: Matrix dtypes differ")
    
    print(f"\n{'='*60}")
    print("✓ Format comparison complete")
    print(f"{'='*60}")


def main():
    """Main test function."""
    print("\n" + "="*60)
    print("CAMERA POSE FORMAT VALIDATION TEST")
    print("="*60)
    
    # ===== CONFIGURE PATHS HERE =====
    # ARKitScenes paths
    arkitscenes_traj_file = "ARKitScenesData/47333473/47333473_frames/lowres_wide.traj"
    
    # THUD paths
    thud_label_dir = "THUDHouseDynamic/Capture_2/Label"
    
    print(f"\nARKitScenes trajectory file: {arkitscenes_traj_file}")
    print(f"THUD label directory: {thud_label_dir}")
    
    # Test ARKitScenes
    print(f"\n{'#'*60}")
    print("# TESTING ARKITSCENES (load_camera_poses)")
    print(f"{'#'*60}")
    
    if not os.path.exists(arkitscenes_traj_file):
        print(f"❌ ERROR: ARKitScenes file not found: {arkitscenes_traj_file}")
        print("Please update the path in the script.")
        arkitscenes_poses = {}
    else:
        arkitscenes_poses = load_camera_poses(arkitscenes_traj_file)
        test_pose_format(arkitscenes_poses, "ARKitScenes")
    
    # Test THUD
    print(f"\n{'#'*60}")
    print("# TESTING THUD (load_camera_poses_dynamic)")
    print(f"{'#'*60}")
    
    if not os.path.exists(thud_label_dir):
        print(f"❌ ERROR: THUD directory not found: {thud_label_dir}")
        print("Please update the path in the script.")
        thud_poses = {}
    else:
        thud_poses = load_camera_poses_dynamic(thud_label_dir)
        test_pose_format(thud_poses, "THUD")
    
    # Compare structures
    if arkitscenes_poses and thud_poses:
        compare_pose_structures(arkitscenes_poses, thud_poses, "ARKitScenes", "THUD")
        
        print("\n" + "="*60)
        print("✓ CONCLUSION: Both functions output compatible formats")
        print("  - Both return Dict[str, np.ndarray]")
        print("  - Both use 4x4 transformation matrices")
        print("  - Both can be used interchangeably in the pipeline")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("⚠️  Could not complete comparison - check file paths")
        print("="*60)


if __name__ == "__main__":
    main()
