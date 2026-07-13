#!/usr/bin/env python
"""
Debug script to verify pose-image alignment in ExAvatar MHR training.

This script loads the training data and SAM3D params, then visualizes:
1. The ground truth image
2. The posed mesh projected onto the image
3. Key parameter values

Usage:
    cd thirdparty/ExAvatar_RELEASE/avatar
    python scripts/debug_pose_alignment.py --subject_id <subject_id>
"""
import argparse
import os
import os.path as osp
import sys

# Setup paths
current_dir = osp.dirname(osp.abspath(__file__))
main_dir = osp.join(current_dir, '..', 'main')
common_dir = osp.join(current_dir, '..', 'common')
if main_dir not in sys.path:
    sys.path.insert(0, main_dir)
if common_dir not in sys.path:
    sys.path.insert(0, common_dir)

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from config import cfg
from glob import glob


def load_sam3d_params(root_path):
    """Load SAM3D parameters from mhr_results.pth"""
    sam3d_results_path = osp.join(root_path, 'sam3d', 'mhr_results.pth')

    if not osp.exists(sam3d_results_path):
        print(f"ERROR: SAM3D results not found at {sam3d_results_path}")
        return None

    print(f"Loading SAM3D results from {sam3d_results_path}")
    data = torch.load(sam3d_results_path, map_location='cpu', weights_only=False)

    # Parse the results
    results_dict = data.get('results', {})
    sam3d_params = {}

    for image_filename, image_result in results_dict.items():
        if image_filename in ['metadata', 'failed_images']:
            continue

        try:
            frame_idx = int(image_filename.split('.')[0])
        except (ValueError, AttributeError):
            continue

        nested_results = image_result.get('results', [])
        if not nested_results:
            continue

        person_result = nested_results[0]
        sam3d_params[frame_idx] = person_result

    return sam3d_params


def load_camera_params(root_path):
    """Load camera parameters from COLMAP format"""
    cam_params = {}

    # Load focal and princpt
    with open(osp.join(root_path, 'sparse', 'cameras.txt')) as f:
        lines = f.readlines()
    for line in lines:
        if line[0] == '#':
            continue
        splitted = line.split()
        _, _, width, height, focal_x, focal_y, princpt_x, princpt_y = splitted
    focal = np.array((float(focal_x), float(focal_y)), dtype=np.float32)
    princpt = np.array((float(princpt_x), float(princpt_y)), dtype=np.float32)

    # Load per-frame R, t
    from pytorch3d.transforms import quaternion_to_matrix
    with open(osp.join(root_path, 'sparse', 'images.txt')) as f:
        lines = f.readlines()
    for line in lines:
        if line[0] == '#':
            continue
        if 'png' not in line:
            continue
        splitted = line.split()
        frame_idx = int(splitted[-1][:-4])
        qw, qx, qy, qz = float(splitted[1]), float(splitted[2]), float(splitted[3]), float(splitted[4])
        tx, ty, tz = float(splitted[5]), float(splitted[6]), float(splitted[7])
        R = quaternion_to_matrix(torch.FloatTensor([qw, qx, qy, qz])).numpy()
        t = np.array([tx, ty, tz], dtype=np.float32)
        cam_params[frame_idx] = {'R': R, 't': t, 'focal': focal, 'princpt': princpt}

    return cam_params


def project_vertices(verts, R, t, focal, princpt):
    """Project 3D vertices to 2D image coordinates"""
    # Transform to camera coordinates: X_cam = R * X_world + t
    verts_cam = np.dot(verts, R.T) + t

    # Project to image plane
    z = verts_cam[:, 2:3]
    z = np.maximum(z, 0.001)  # Avoid division by zero

    x_proj = verts_cam[:, 0:1] * focal[0] / z + princpt[0]
    y_proj = verts_cam[:, 1:2] * focal[1] / z + princpt[1]

    return np.concatenate([x_proj, y_proj], axis=1)


def visualize_pose_alignment(root_path, output_dir, num_frames=10):
    """Main visualization function"""
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    sam3d_params = load_sam3d_params(root_path)
    if sam3d_params is None:
        return

    cam_params = load_camera_params(root_path)

    # Load image paths
    img_paths = {}
    img_path_list = glob(osp.join(root_path, 'images', '*.png'))
    for img_path in img_path_list:
        frame_idx = int(img_path.split('/')[-1][:-4])
        img_paths[frame_idx] = img_path

    # Get common frame indices
    common_frames = sorted(set(sam3d_params.keys()) & set(cam_params.keys()) & set(img_paths.keys()))
    print(f"Found {len(common_frames)} frames with all data available")

    if len(common_frames) == 0:
        print("ERROR: No common frames found!")
        return

    # Process frames
    frames_to_process = common_frames[:num_frames]

    for frame_idx in frames_to_process:
        print(f"\nProcessing frame {frame_idx}...")

        # Load image
        img = cv2.imread(img_paths[frame_idx])
        img_height, img_width = img.shape[:2]

        # Get SAM3D params
        params = sam3d_params[frame_idx]
        cam = cam_params[frame_idx]

        # Print parameter info
        print(f"  Available keys: {list(params.keys())}")

        # Check for vertices
        verts = None
        if 'pred_vertices' in params:
            verts = params['pred_vertices']
            if isinstance(verts, torch.Tensor):
                verts = verts.cpu().numpy()
            print(f"  pred_vertices: shape={verts.shape}, range=[{verts.min():.3f}, {verts.max():.3f}]")
        elif 'vertices' in params:
            verts = params['vertices']
            if isinstance(verts, torch.Tensor):
                verts = verts.cpu().numpy()

        # Print pose params info
        for key in ['global_rot', 'body_pose_params', 'hand_pose_params', 'shape_params',
                    'pred_cam_t', 'trans', 'mhr_model_params', 'model_params', 'pred_pose_raw']:
            if key in params:
                val = params[key]
                if isinstance(val, torch.Tensor):
                    val = val.cpu().numpy()
                if hasattr(val, 'shape'):
                    print(f"  {key}: shape={val.shape}")
                    if key in ['global_rot', 'pred_cam_t', 'trans']:
                        print(f"    values: {val.flatten()[:6]}")

        # Apply translation if available
        trans = None
        if 'pred_cam_t' in params:
            trans = params['pred_cam_t']
        elif 'trans' in params:
            trans = params['trans']

        if trans is not None:
            if isinstance(trans, torch.Tensor):
                trans = trans.cpu().numpy()
            trans = trans.flatten()[:3]
            print(f"  Translation: {trans}")

        if verts is not None:
            # Reshape if needed
            if verts.ndim == 3:
                verts = verts[0]  # [1, V, 3] -> [V, 3]

            # Apply translation
            if trans is not None:
                verts_translated = verts + trans
            else:
                verts_translated = verts

            # Project to 2D
            verts_2d = project_vertices(verts_translated, cam['R'], cam['t'], cam['focal'], cam['princpt'])

            # Create visualization
            vis_img = img.copy()

            # Draw vertices as points
            for i in range(0, len(verts_2d), 50):  # Draw every 50th vertex
                x, y = int(verts_2d[i, 0]), int(verts_2d[i, 1])
                if 0 <= x < img_width and 0 <= y < img_height:
                    cv2.circle(vis_img, (x, y), 2, (0, 255, 0), -1)

            # Draw bounding box of projected mesh
            x_min = max(0, int(verts_2d[:, 0].min()))
            x_max = min(img_width, int(verts_2d[:, 0].max()))
            y_min = max(0, int(verts_2d[:, 1].min()))
            y_max = min(img_height, int(verts_2d[:, 1].max()))
            cv2.rectangle(vis_img, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)

            # Add text info
            info_text = [
                f"Frame: {frame_idx}",
                f"Vertices: {verts.shape}",
                f"Trans: {trans if trans is not None else 'N/A'}",
            ]
            for i, text in enumerate(info_text):
                cv2.putText(vis_img, text, (10, 30 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Save visualization
            output_path = osp.join(output_dir, f'frame_{frame_idx:05d}_alignment.png')
            cv2.imwrite(output_path, vis_img)
            print(f"  Saved: {output_path}")

            # Also save original image
            cv2.imwrite(osp.join(output_dir, f'frame_{frame_idx:05d}_original.png'), img)
        else:
            print(f"  WARNING: No vertices found for frame {frame_idx}")

    print(f"\nVisualization complete. Results saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, required=True, help='Subject ID')
    parser.add_argument('--output_dir', type=str, default='debug_alignment', help='Output directory')
    parser.add_argument('--num_frames', type=int, default=10, help='Number of frames to visualize')
    parser.add_argument('--data_root', type=str, default='/data1/datasets/NeuMan/preprocessed/NeuMan',
                        help='Root path for NeuMan data')
    args = parser.parse_args()

    root_path = osp.join(args.data_root, args.subject_id)
    if not osp.exists(root_path):
        print(f"ERROR: Data path not found: {root_path}")
        return

    output_dir = osp.join(root_path, args.output_dir)

    visualize_pose_alignment(root_path, output_dir, args.num_frames)


if __name__ == '__main__':
    main()
