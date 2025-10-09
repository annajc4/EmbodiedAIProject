""" ## THUD Camera Intrinsics Utilities

THUD stores camera intrinsics in a **normalized projection matrix** format, not standard pixel coordinates. We need to convert them to the standard 3x3 camera matrix K.

**THUD Format** (from JSON):
```json
"camera_intrinsic": [
  [1.25751638, 0.0, 0.0],
  [0.0, 1.73205078, 0.0],
  [0.0, 0.0, -1.0]
]
```

**Standard Format** (what we need):
```
K = [[fx,  0, cx],
     [ 0, fy, cy],
     [ 0,  0,  1]]
```

**Conversion Formula**:
- `fx = normalized_K[0,0] × (image_width / 2)`
- `fy = normalized_K[1,1] × (image_height / 2)`
- `cx = image_width / 2` (principal point at center)
- `cy = image_height / 2` """

import os
import numpy as np


def load_thud_camera_intrinsics(label_dir: str, image_width: int = 730, image_height: int = 530) -> np.ndarray:
    """
    Load and convert THUD camera intrinsics from normalized projection matrix to pixel coordinates.
    
    THUD stores intrinsics as normalized projection matrices where:
    - fx_normalized and fy_normalized are relative to half the image dimensions
    - Principal point is assumed to be at the image center
    
    Args:
        label_dir: Path to THUD Label directory containing captures_*.json files
        image_width: THUD image width in pixels (default: 730)
        image_height: THUD image height in pixels (default: 530)
        
    Returns:
        3x3 camera intrinsic matrix K in pixel coordinates
    """
    import json
    import glob
    
    # Find first captures JSON file
    json_files = glob.glob(os.path.join(label_dir, "captures_*.json"))
    if not json_files:
        raise FileNotFoundError(f"No captures_*.json files found in {label_dir}")
    
    # Load intrinsics from first capture
    with open(json_files[0], 'r') as f:
        data = json.load(f)
    
    # Extract from first capture's sensor data
    if not data.get('captures'):
        raise ValueError("No captures found in JSON file")
    
    sensor = data['captures'][0].get('sensor', {})
    cam_intrinsic_normalized = sensor.get('camera_intrinsic', None)
    
    if cam_intrinsic_normalized is None:
        raise ValueError("No camera_intrinsic field found in sensor data")
    
    # Convert to numpy array
    cam_intrinsic_normalized = np.array(cam_intrinsic_normalized)
    
    print(f"📊 THUD Normalized Intrinsics:")
    print(cam_intrinsic_normalized)
    
    # Extract normalized focal lengths
    fx_norm = cam_intrinsic_normalized[0, 0]
    fy_norm = cam_intrinsic_normalized[1, 1]
    
    # Convert to pixel coordinates
    # Formula: fx_pixel = fx_normalized × (width / 2)
    fx = fx_norm * (image_width / 2.0)
    fy = fy_norm * (image_height / 2.0)
    
    # Principal point at image center
    cx = image_width / 2.0
    cy = image_height / 2.0
    
    # Build standard 3x3 intrinsic matrix
    K = np.array([
        [fx,  0.0, cx],
        [0.0, fy,  cy],
        [0.0, 0.0, 1.0]
    ])
    
    print(f"\n✅ Converted to Pixel Intrinsics:")
    print(K)
    print(f"   fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    
    return K


def verify_thud_intrinsics(label_dir: str):
    """
    Diagnostic function to verify THUD intrinsics conversion.
    Prints detailed information about the conversion process.
    """
    print("="*70)
    print("THUD Camera Intrinsics Verification")
    print("="*70)
    
    K = load_thud_camera_intrinsics(label_dir)
    
    print(f"\n📐 Camera Parameters:")
    print(f"   Horizontal FOV: ~{2 * np.arctan(365 / K[0,0]) * 180 / np.pi:.1f}°")
    print(f"   Vertical FOV: ~{2 * np.arctan(265 / K[1,1]) * 180 / np.pi:.1f}°")
    print(f"   Aspect ratio (fx/fy): {K[0,0] / K[1,1]:.3f}")
    
    print("\n✅ This intrinsic matrix is ready to use for 3D projection!")
    print("="*70)
    
    return K
