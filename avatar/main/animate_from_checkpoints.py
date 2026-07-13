"""
Animate script that loads from triplane.pth and GSLayer checkpoint.

This script creates the model directly and loads pretrained weights using
load_pretrained_checkpoints, instead of loading from a full training snapshot.

Usage:
    python animate_from_checkpoints.py \
        --subject_id SUBJECT_ID \
        --triplane_checkpoint /path/to/triplane.pth \
        --gslayer_checkpoint /path/to/model_checkpoint.pth \
        --motion_path /path/to/mhr_results.pth \
        [--output_dir /path/to/output]
"""
import argparse
import os
import os.path as osp
import sys

# Add paths for imports - must be done before any other imports
current_dir = osp.dirname(osp.abspath(__file__))
root_dir = osp.join(current_dir, '..')
common_dir = osp.join(root_dir, 'common')
if common_dir not in sys.path:
    sys.path.insert(0, common_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import torch
import numpy as np
import json
import cv2
from glob import glob
from tqdm import tqdm
from config import cfg
from nets.module_sam import SceneGaussian, HumanGaussianSAM, SAM3DParamDict, GaussianRenderer
from utils.sam import sam_3d


def parse_args():
    parser = argparse.ArgumentParser(description='Animate from triplane and GSLayer checkpoints')
    parser.add_argument('--subject_id', type=str, required=True, help='Subject ID')
    parser.add_argument('--triplane_checkpoint', type=str, required=True, 
                        help='Path to triplane checkpoint (.pth)')
    parser.add_argument('--gslayer_checkpoint', type=str, required=True,
                        help='Path to GSLayer checkpoint (.pth) - can be full model snapshot or just GSLayer weights')
    parser.add_argument('--motion_path', type=str, required=True,
                        help='Path to motion data (mhr_results.pth file or directory with cam_params)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for rendered results')
    args = parser.parse_args()
    return args


class SimpleModel(torch.nn.Module):
    """Simplified model that only contains human_gaussian and gaussian_renderer."""
    
    def __init__(self, human_gaussian):
        super(SimpleModel, self).__init__()
        self.human_gaussian = human_gaussian
        self.gaussian_renderer = GaussianRenderer()
    
    def forward(self, sam3d_param, cam_param, render_shape):
        """Forward pass for animation."""
        human_asset, human_asset_refined, human_offset, mesh_neutral_pose = self.human_gaussian(sam3d_param, cam_param)
        human_render = self.gaussian_renderer(human_asset, render_shape, cam_param)
        return human_render, human_asset, mesh_neutral_pose


def load_sam3d_params(motion_path):
    """Load SAM 3D parameters from mhr_results.pth file."""
    sam3d_params = {}
    avg_shape_param = None
    
    if not osp.exists(motion_path):
        raise RuntimeError(f"Motion path not found: {motion_path}")
    
    print(f"Loading SAM 3D results from {motion_path}")
    
    def to_numpy(val):
        if isinstance(val, torch.Tensor):
            return val.cpu().numpy().astype(np.float32)
        elif isinstance(val, np.ndarray):
            return val.astype(np.float32)
        else:
            return np.array(val, dtype=np.float32)
    
    data = torch.load(motion_path, map_location='cpu', weights_only=False)
    results_dict = data.get('results', {})
    
    for image_filename, image_result in results_dict.items():
        if image_filename in ['metadata', 'failed_images']:
            continue
        try:
            frame_idx = int(image_filename.split('.')[0])
        except (ValueError, AttributeError):
            continue
        
        nested_results = image_result.get('results', [])
        if not nested_results or len(nested_results) == 0:
            continue
        
        person_result = nested_results[0]
        sam3d_output = {}
        
        if 'pred_vertices' in person_result:
            sam3d_output['pred_vertices'] = to_numpy(person_result['pred_vertices'])
        if 'pred_keypoints_3d' in person_result:
            sam3d_output['pred_keypoints_3d'] = to_numpy(person_result['pred_keypoints_3d'])
        if 'pred_pose_raw' in person_result:
            sam3d_output['pred_pose_raw'] = to_numpy(person_result['pred_pose_raw'])
        if 'pred_cam_t' in person_result:
            sam3d_output['pred_cam_t'] = to_numpy(person_result['pred_cam_t'])
        elif 'trans' in person_result:
            sam3d_output['pred_cam_t'] = to_numpy(person_result['trans'])
        if 'global_rot' in person_result:
            sam3d_output['global_rot'] = to_numpy(person_result['global_rot'])
        if 'body_pose_params' in person_result:
            sam3d_output['body_pose_params'] = to_numpy(person_result['body_pose_params'])
        if 'hand_pose_params' in person_result:
            sam3d_output['hand_pose_params'] = to_numpy(person_result['hand_pose_params'])
        if 'shape_params' in person_result:
            sam3d_output['shape_params'] = to_numpy(person_result['shape_params'])
        if 'scale_params' in person_result:
            sam3d_output['scale_params'] = to_numpy(person_result['scale_params'])
        
        # Check if camera parameters are stored in the pth file
        if 'cam_int' in person_result or 'focal_length' in person_result:
            if 'cam_int' in person_result:
                cam_int = to_numpy(person_result['cam_int'])
                if cam_int.shape == (3, 3):
                    sam3d_output['focal'] = np.array([cam_int[0, 0], cam_int[1, 1]], dtype=np.float32)
                    sam3d_output['princpt'] = np.array([cam_int[0, 2], cam_int[1, 2]], dtype=np.float32)
            elif 'focal_length' in person_result:
                focal = to_numpy(person_result['focal_length'])
                if isinstance(focal, np.ndarray) and focal.shape == (2,):
                    sam3d_output['focal'] = focal
                else:
                    focal_val = float(focal) if not isinstance(focal, np.ndarray) else float(focal.item() if focal.size == 1 else focal[0])
                    sam3d_output['focal'] = np.array([focal_val, focal_val], dtype=np.float32)
        
        if sam3d_output:
            sam3d_params[frame_idx] = sam3d_output
    
    print(f"Loaded SAM 3D parameters for {len(sam3d_params)} frames")
    
    # Calculate average shape parameter
    shape_params_list = []
    for frame_idx, frame_data in sam3d_params.items():
        if 'shape_params' in frame_data:
            shape_params = frame_data['shape_params']
            if isinstance(shape_params, np.ndarray):
                shape_params_list.append(shape_params)
    
    if len(shape_params_list) > 0:
        avg_shape_param_np = np.mean(shape_params_list, axis=0)
        avg_shape_param = torch.FloatTensor(avg_shape_param_np)
        print(f"Calculated average shape_param from {len(shape_params_list)} frames, shape: {avg_shape_param.shape}")
    
    return sam3d_params, avg_shape_param


def load_sam3d_params_phone(motion_path, subject_id):
    """Load SAM 3D parameters from phone-videos dataset format.

    Phone-videos uses filenames like: test_{subject}_frame_{frame:06d}.jpg
    or train_{subject}_frame_{frame:06d}.jpg

    Args:
        motion_path: Path to mhr_results.pth file
        subject_id: Subject ID to filter (e.g., "5" or 5)

    Returns:
        sam3d_params: Dict mapping frame_idx -> SAM3D parameters
        avg_shape_param: Average shape parameter tensor
    """
    sam3d_params = {}
    avg_shape_param = None

    if not osp.exists(motion_path):
        raise RuntimeError(f"Motion path not found: {motion_path}")

    print(f"Loading SAM 3D results from {motion_path} for subject {subject_id}")

    def to_numpy(val):
        if isinstance(val, torch.Tensor):
            return val.cpu().numpy().astype(np.float32)
        elif isinstance(val, np.ndarray):
            return val.astype(np.float32)
        else:
            return np.array(val, dtype=np.float32)

    def parse_phone_filename(filename):
        """Parse phone-videos filename format.

        Format: {split}_{subject}_frame_{frame:06d}.jpg
        Example: test_5_frame_000123.jpg -> (subject_id=5, frame_idx=123)

        Returns: (subject_id, frame_idx) or (None, None) if parsing fails
        """
        base = filename.split('.')[0]
        if '_frame_' not in base:
            return None, None

        try:
            parts = base.split('_frame_')
            frame_idx = int(parts[1])
            prefix_parts = parts[0].split('_')
            subj_id = prefix_parts[-1] if len(prefix_parts) >= 2 else None
            return subj_id, frame_idx
        except (ValueError, IndexError):
            return None, None

    data = torch.load(motion_path, map_location='cpu', weights_only=False)
    results_dict = data.get('results', {})

    subject_id_str = str(subject_id)

    for image_filename, image_result in results_dict.items():
        if image_filename in ['metadata', 'failed_images']:
            continue

        # Parse phone-videos filename format
        subj_id, frame_idx = parse_phone_filename(image_filename)
        if subj_id is None or frame_idx is None:
            continue

        # Filter by subject_id
        if subj_id != subject_id_str:
            continue

        nested_results = image_result.get('results', [])
        if not nested_results or len(nested_results) == 0:
            continue

        person_result = nested_results[0]
        sam3d_output = {}

        if 'pred_vertices' in person_result:
            sam3d_output['pred_vertices'] = to_numpy(person_result['pred_vertices'])
        if 'pred_keypoints_3d' in person_result:
            sam3d_output['pred_keypoints_3d'] = to_numpy(person_result['pred_keypoints_3d'])
        if 'pred_pose_raw' in person_result:
            sam3d_output['pred_pose_raw'] = to_numpy(person_result['pred_pose_raw'])
        if 'pred_cam_t' in person_result:
            sam3d_output['pred_cam_t'] = to_numpy(person_result['pred_cam_t'])
        elif 'trans' in person_result:
            sam3d_output['pred_cam_t'] = to_numpy(person_result['trans'])
        if 'global_rot' in person_result:
            sam3d_output['global_rot'] = to_numpy(person_result['global_rot'])
        if 'body_pose_params' in person_result:
            sam3d_output['body_pose_params'] = to_numpy(person_result['body_pose_params'])
        if 'hand_pose_params' in person_result:
            sam3d_output['hand_pose_params'] = to_numpy(person_result['hand_pose_params'])
        if 'shape_params' in person_result:
            sam3d_output['shape_params'] = to_numpy(person_result['shape_params'])
        if 'scale_params' in person_result:
            sam3d_output['scale_params'] = to_numpy(person_result['scale_params'])
        if 'expr_params' in person_result:
            sam3d_output['expr_params'] = to_numpy(person_result['expr_params'])

        # Check if camera parameters are stored in the pth file
        if 'cam_int' in person_result or 'focal_length' in person_result:
            if 'cam_int' in person_result:
                cam_int = to_numpy(person_result['cam_int'])
                if cam_int.shape == (3, 3):
                    sam3d_output['focal'] = np.array([cam_int[0, 0], cam_int[1, 1]], dtype=np.float32)
                    sam3d_output['princpt'] = np.array([cam_int[0, 2], cam_int[1, 2]], dtype=np.float32)
            elif 'focal_length' in person_result:
                focal = to_numpy(person_result['focal_length'])
                if isinstance(focal, np.ndarray) and focal.shape == (2,):
                    sam3d_output['focal'] = focal
                else:
                    focal_val = float(focal) if not isinstance(focal, np.ndarray) else float(focal.item() if focal.size == 1 else focal[0])
                    sam3d_output['focal'] = np.array([focal_val, focal_val], dtype=np.float32)

        if sam3d_output:
            sam3d_params[frame_idx] = sam3d_output

    print(f"Loaded SAM 3D parameters for {len(sam3d_params)} frames (subject {subject_id})")

    # Calculate average shape parameter
    shape_params_list = []
    for frame_idx, frame_data in sam3d_params.items():
        if 'shape_params' in frame_data:
            shape_params = frame_data['shape_params']
            if isinstance(shape_params, np.ndarray):
                shape_params_list.append(shape_params)

    if len(shape_params_list) > 0:
        avg_shape_param_np = np.mean(shape_params_list, axis=0)
        avg_shape_param = torch.FloatTensor(avg_shape_param_np)
        print(f"Calculated average shape_param from {len(shape_params_list)} frames, shape: {avg_shape_param.shape}")

    return sam3d_params, avg_shape_param


def create_model_from_checkpoints(triplane_path, gslayer_path, avg_shape_param=None):
    """Create model and load pretrained triplane and GSLayer weights.
    
    Args:
        triplane_path: Path to triplane checkpoint (.pth)
        gslayer_path: Path to GSLayer checkpoint (.pth) - can be full snapshot or just GSLayer weights
        avg_shape_param: Optional average shape parameter tensor
    
    Returns:
        model: SimpleModel on CUDA
    """
    print("Creating HumanGaussianSAM model...")
    human_gaussian = HumanGaussianSAM(avg_shape_param=avg_shape_param)
    with torch.no_grad():
        human_gaussian.init()
    
    # Create simplified model
    model = SimpleModel(human_gaussian)
    model = model.cuda()
    
    # Load pretrained checkpoints
    print(f"Loading pretrained checkpoints...")
    print(f"  Triplane: {triplane_path}")
    print(f"  GSLayer: {gslayer_path}")
    model.human_gaussian.load_pretrained_checkpoints(
        triplane_path=triplane_path,
        gslayer_checkpoint_path=gslayer_path
    )
    
    model.eval()
    return model


def main():
    args = parse_args()
    
    # Set up configuration
    cfg.set_args(args.subject_id, output_dir=args.output_dir)
    
    # Load motion parameters
    # Try original loader first (NeuMan format)
    sam3d_params, avg_shape_param = load_sam3d_params(args.motion_path)

    # If no frames loaded, try phone-videos format loader
    if len(sam3d_params) == 0:
        print("No frames loaded with NeuMan format, trying phone-videos format...")
        sam3d_params, avg_shape_param = load_sam3d_params_phone(args.motion_path, args.subject_id)

    if len(sam3d_params) == 0:
        raise RuntimeError("No motion parameters loaded!")
    
    # Set SAM 3D identity info from loaded parameters
    if sam_3d is not None:
        first_frame_idx = min(sam3d_params.keys())
        first_result = sam3d_params[first_frame_idx]
        shape_param = None
        if 'shape_params' in first_result:
            shape_param = torch.from_numpy(first_result['shape_params']).float().cuda()
            if shape_param.dim() == 1:
                shape_param = shape_param.unsqueeze(0)
        
        if hasattr(sam_3d, 'set_id_info_MHR'):
            sam_3d.set_id_info_MHR(shape_param=shape_param, face_offset=None, joint_offset=None)
        elif hasattr(sam_3d, 'set_id_info'):
            sam_3d.set_id_info(shape_param=shape_param, face_offset=None, joint_offset=None)
        if shape_param is not None:
            sam_3d.shape_param = shape_param
    
    # Create model from checkpoints
    model = create_model_from_checkpoints(
        triplane_path=args.triplane_checkpoint,
        gslayer_path=args.gslayer_checkpoint,
        avg_shape_param=avg_shape_param
    )
    
    # Determine output paths
    motion_name = osp.basename(args.motion_path).replace('.pth', '')
    
    if args.output_dir is not None:
        output_base = osp.abspath(args.output_dir)
        subject_output_dir = osp.join(output_base, args.subject_id)
        output_dir = osp.join(subject_output_dir, 'mhr_results_output')
        video_output_path = osp.join(subject_output_dir, 'mhr_results.mp4')
        os.makedirs(output_dir, exist_ok=True)
    else:
        output_dir = osp.join('.', motion_name + '_output')
        video_output_path = osp.join('.', motion_name + '.mp4')
        os.makedirs(output_dir, exist_ok=True)
    
    print(f"Saving output video to: {video_output_path}")
    print(f"Saving individual images to: {output_dir}/")
    
    # Get frame list
    frame_idx_list = sorted(sam3d_params.keys())
    
    # Determine render shape
    render_shape = (1024, 1024)  # Default
    
    # Try to infer from dataset directory
    base_dir = osp.dirname(osp.dirname(args.motion_path))  # Go up from sam3d/mhr_results.pth
    dataset_img_path = osp.join(base_dir, 'frames', str(frame_idx_list[0]) + '.png')
    if osp.exists(dataset_img_path):
        render_shape = cv2.imread(dataset_img_path).shape[:2]
    else:
        # Try standard dataset path
        dataset_img_path = osp.join('..', 'data', cfg.dataset, 'data', cfg.subject_id, 'frames', str(frame_idx_list[0]) + '.png')
        if osp.exists(dataset_img_path):
            render_shape = cv2.imread(dataset_img_path).shape[:2]
    
    print(f"Render shape: {render_shape}")
    
    video_out = cv2.VideoWriter(video_output_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (render_shape[1], render_shape[0]))
    
    for frame_idx in tqdm(frame_idx_list, desc="Rendering frames"):
        # Load camera parameters
        cam_param = None
        if frame_idx in sam3d_params and 'focal' in sam3d_params[frame_idx]:
            focal = sam3d_params[frame_idx]['focal']
            princpt = sam3d_params[frame_idx].get('princpt', np.array([render_shape[1]/2, render_shape[0]/2], dtype=np.float32))
            cam_param = {
                'R': torch.eye(3).float().cuda(),
                't': torch.zeros((3)).float().cuda(),
                'focal': torch.FloatTensor(focal).cuda(),
                'princpt': torch.FloatTensor(princpt).cuda()
            }
        else:
            # Try to load from cam_params directory
            cam_param_path = osp.join(base_dir, 'cam_params', str(frame_idx) + '.json')
            if osp.exists(cam_param_path):
                with open(cam_param_path) as f:
                    cam_param = {k: torch.FloatTensor(v).cuda() for k, v in json.load(f).items()}
            else:
                # Use default camera if not found
                cam_param = {
                    'R': torch.eye(3).float().cuda(),
                    't': torch.zeros((3)).float().cuda(),
                    'focal': torch.FloatTensor([1500, 1500]).cuda(),
                    'princpt': torch.FloatTensor([render_shape[1]/2, render_shape[0]/2]).cuda()
                }
        
        # Get SAM 3D parameters for this frame
        sam3d_result = sam3d_params.get(frame_idx, {})
        sam3d_param = {}
        
        if 'global_rot' in sam3d_result:
            sam3d_param['global_rot'] = torch.from_numpy(sam3d_result['global_rot']).float().cuda()
            if sam3d_param['global_rot'].dim() == 0:
                sam3d_param['global_rot'] = sam3d_param['global_rot'].unsqueeze(0)
        else:
            sam3d_param['global_rot'] = torch.zeros((3,)).float().cuda()
        
        if 'body_pose_params' in sam3d_result:
            sam3d_param['body_pose_params'] = torch.from_numpy(sam3d_result['body_pose_params']).float().cuda()
        else:
            sam3d_param['body_pose_params'] = torch.zeros((130,)).float().cuda()
        
        if 'hand_pose_params' in sam3d_result:
            sam3d_param['hand_pose_params'] = torch.from_numpy(sam3d_result['hand_pose_params']).float().cuda()
        else:
            sam3d_param['hand_pose_params'] = torch.zeros((108,)).float().cuda()
        
        # Get dimension info from model if available
        if hasattr(model.human_gaussian, 'mhr_head'):
            mhr_head = model.human_gaussian.mhr_head
            num_scale_comps = getattr(mhr_head, 'num_scale_comps', 28)
            num_shape_comps = getattr(mhr_head, 'num_shape_comps', 45)
            num_face_comps = getattr(mhr_head, 'num_face_comps', 72)
        else:
            num_scale_comps = 28
            num_shape_comps = 45
            num_face_comps = 72
        
        if 'scale_params' in sam3d_result:
            sam3d_param['scale_params'] = torch.from_numpy(sam3d_result['scale_params']).float().cuda()
        else:
            sam3d_param['scale_params'] = torch.zeros((num_scale_comps,)).float().cuda()
        
        if 'shape_params' in sam3d_result:
            sam3d_param['shape_params'] = torch.from_numpy(sam3d_result['shape_params']).float().cuda()
        else:
            sam3d_param['shape_params'] = torch.zeros((num_shape_comps,)).float().cuda()
        
        if 'pred_cam_t' in sam3d_result:
            sam3d_param['trans'] = torch.from_numpy(sam3d_result['pred_cam_t']).float().cuda()
        elif 'trans' in sam3d_result:
            sam3d_param['trans'] = torch.from_numpy(sam3d_result['trans']).float().cuda()
        else:
            sam3d_param['trans'] = torch.zeros((3,)).float().cuda()
        
        # Expression params (zero for now)
        sam3d_param['expr_params'] = torch.zeros((num_face_comps,)).float().cuda()
        
        # Forward pass
        with torch.no_grad():
            human_render, human_asset, mesh_neutral_pose = model(sam3d_param, cam_param, render_shape)
        
        # Get rendered image
        render = (human_render['img'].cpu().numpy().transpose(1, 2, 0)[:, :, ::-1] * 255).copy().astype(np.uint8)
        
        out = cv2.putText(render.copy(), str(frame_idx), (int(render.shape[1]*0.05), int(render.shape[0]*0.05)), 
                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, 2)
        video_out.write(out)
        cv2.imwrite(osp.join(output_dir, f'{frame_idx:05d}.png'), out)
    
    video_out.release()
    print(f"Animation complete! Video saved to: {video_output_path}")
    print(f"Individual frames saved to: {output_dir}/")


if __name__ == "__main__":
    main()
