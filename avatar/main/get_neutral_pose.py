import torch
import argparse
from tqdm import tqdm
import numpy as np
from config import cfg
from base import Tester
import os
import os.path as osp
import json
import random
import cv2
from glob import glob
from utils.sam import sam_3d
from pytorch3d.renderer import look_at_view_transform
from pytorch3d.structures import Meshes
from pytorch3d.transforms import axis_angle_to_matrix
from pytorch3d.io import save_obj
import math

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--test_epoch', type=str, dest='test_epoch')
    args = parser.parse_args()

    assert args.subject_id, "Please set sequence name"
    assert args.test_epoch, 'Test epoch is required.'
    return args

def main():
    # argument parse and create log
    args = parse_args()
    cfg.set_args(args.subject_id)

    tester = Tester(args.test_epoch)

    # Load SAM 3D parameters from dataset
    root_path = osp.join('..', 'data', cfg.dataset, 'data', cfg.subject_id)
    sam3d_results_path = osp.join(root_path, 'sam3d', 'mhr_results.pth')
    
    # Load SAM 3D parameters from mhr_results.pth file
        sam3d_params = {}
    if osp.exists(sam3d_results_path):
        print(f"Loading SAM 3D results from {sam3d_results_path}")
        try:
            import gc
            data = torch.load(sam3d_results_path, map_location='cpu', weights_only=False)
            results_dict = data.get('results', {})
            
            def to_numpy(val):
                if isinstance(val, torch.Tensor):
                    result = val.cpu().numpy().astype(np.float32)
                    return result
                elif isinstance(val, np.ndarray):
                    return val.astype(np.float32)
                else:
                    return np.array(val, dtype=np.float32)
            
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
                elif 'vertices' in person_result:
                    sam3d_output['pred_vertices'] = to_numpy(person_result['vertices'])
                
                if 'pred_keypoints_3d' in person_result:
                    sam3d_output['pred_keypoints_3d'] = to_numpy(person_result['pred_keypoints_3d'])
                elif 'pred_joint_coords' in person_result:
                    sam3d_output['pred_joint_coords'] = to_numpy(person_result['pred_joint_coords'])
                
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
                
                if sam3d_output:
                    sam3d_params[frame_idx] = sam3d_output
            
            print(f"Loaded SAM 3D parameters for {len(sam3d_params)} frames")
        except Exception as e:
            print(f"Error loading SAM 3D results: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"Warning: SAM 3D results file not found at {sam3d_results_path}")
        print("Will use neutral pose parameters.")
    
    # Set SAM 3D identity info from loaded parameters
    if sam_3d is not None and len(sam3d_params) > 0:
        # Use shape params from first frame if available
        first_frame_idx = min(sam3d_params.keys())
        first_result = sam3d_params[first_frame_idx]
        shape_param = None
        if 'shape_params' in first_result:
            shape_param = torch.from_numpy(first_result['shape_params']).float().cuda()
            if shape_param.dim() == 1:
                shape_param = shape_param.unsqueeze(0)
        
        if hasattr(sam_3d, 'set_id_info'):
            sam_3d.set_id_info(shape_param=shape_param, face_offset=None, joint_offset=None)
        if shape_param is not None:
            sam_3d.shape_param = shape_param

    tester.sam3d_params = sam3d_params if len(sam3d_params) > 0 else None
    tester._make_model()
    
    render_shape = (1024, 1024)
    
    # Create SAM 3D parameter structure for neutral pose
    # Use parameters from first frame if available, otherwise use zeros
    if len(sam3d_params) > 0:
        first_frame_idx = min(sam3d_params.keys())
        first_result = sam3d_params[first_frame_idx]
        
        # Create neutral pose by zeroing out pose parameters but keeping shape/scale
        sam3d_param = {}
        
        # Translation (use from loaded data or default)
        # Set translation to position mesh in world space (will be viewed from different camera angles)
        # For neutral pose, we want the mesh centered at origin or slightly offset
        if 'pred_cam_t' in first_result:
            trans = torch.from_numpy(first_result['pred_cam_t']).float().cuda()
            if trans.dim() == 2:
                trans = trans[0]
            # Reset translation to center the mesh (camera will rotate around it)
            # Keep only z offset for depth
            sam3d_param['trans'] = torch.FloatTensor([0, 0, 0]).float().cuda()  # Center at origin
        else:
            sam3d_param['trans'] = torch.FloatTensor([0, 0, 0]).float().cuda()  # Center at origin
        
        # Global rotation (zero for neutral pose)
        sam3d_param['global_rot'] = torch.zeros((3,)).float().cuda()
        
        # Body pose (zero for neutral pose)
        if 'body_pose_params' in first_result:
            body_pose_shape = first_result['body_pose_params'].shape
            sam3d_param['body_pose_params'] = torch.zeros(body_pose_shape).float().cuda()
        else:
            sam3d_param['body_pose_params'] = torch.zeros((130,)).float().cuda()
        
        # Hand pose (zero for neutral pose)
        if 'hand_pose_params' in first_result:
            hand_pose_shape = first_result['hand_pose_params'].shape
            sam3d_param['hand_pose_params'] = torch.zeros(hand_pose_shape).float().cuda()
        else:
            sam3d_param['hand_pose_params'] = torch.zeros((108,)).float().cuda()
        
        # Scale params (use from loaded data or zero)
        if 'scale_params' in first_result:
            scale_params = torch.from_numpy(first_result['scale_params']).float().cuda()
            if scale_params.dim() == 1:
                scale_params = scale_params.unsqueeze(0)
            sam3d_param['scale_params'] = scale_params[0]
        else:
            # Default: 28 scale components
            num_scale_comps = tester.model.module.human_gaussian.mhr_head.num_scale_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 28
            sam3d_param['scale_params'] = torch.zeros((num_scale_comps,)).float().cuda()
        
        # Shape params (use from loaded data or from sam_3d)
        if hasattr(sam_3d, 'shape_param') and sam_3d.shape_param is not None:
            sam3d_param['shape_params'] = sam_3d.shape_param[0] if sam_3d.shape_param.dim() == 2 else sam_3d.shape_param
        elif 'shape_params' in first_result:
            shape_params = torch.from_numpy(first_result['shape_params']).float().cuda()
            if shape_params.dim() == 1:
                sam3d_param['shape_params'] = shape_params
            else:
                sam3d_param['shape_params'] = shape_params[0]
        else:
            # Default: 45 shape components
            num_shape_comps = tester.model.module.human_gaussian.mhr_head.num_shape_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 45
            sam3d_param['shape_params'] = torch.zeros((num_shape_comps,)).float().cuda()
        
        # Expression params (zero for neutral pose)
        # Default: 72 face components
        num_face_comps = tester.model.module.human_gaussian.mhr_head.num_face_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 72
        sam3d_param['expr_params'] = torch.zeros((num_face_comps,)).float().cuda()
    else:
        # Fallback: create minimal neutral pose structure with default dimensions
        num_scale_comps = tester.model.module.human_gaussian.mhr_head.num_scale_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 28
        num_shape_comps = tester.model.module.human_gaussian.mhr_head.num_shape_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 45
        num_face_comps = tester.model.module.human_gaussian.mhr_head.num_face_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 72
    
    sam3d_param = {
            'trans': torch.FloatTensor([0, 0, 2.0]).float().cuda(),  # Moderate z distance for partial view
            'global_rot': torch.zeros((3,)).float().cuda(),
            'body_pose_params': torch.zeros((130,)).float().cuda(),
            'hand_pose_params': torch.zeros((108,)).float().cuda(),
            'scale_params': torch.zeros((num_scale_comps,)).float().cuda(),
            'shape_params': torch.zeros((num_shape_comps,)).float().cuda(),
            'expr_params': torch.zeros((num_face_comps,)).float().cuda(),
    }
    
    # Base focal length - increase for more zoom (closer view), decrease for wider view
    # Higher focal = narrower FOV = more zoomed in = shows less of the body
    base_focal = 250.0
    # For partial body view, use higher focal length (more zoomed in)
    zoom_focal = base_focal * 2.0  # 2x zoom for partial body view
    
    cam_param = {'R': torch.FloatTensor(((1,0,0), (0,1,0), (0,0,1))).float().cuda(), \
                't': torch.zeros((3)).float().cuda(), \
                'focal': torch.FloatTensor((zoom_focal, zoom_focal)).cuda(), \
                'princpt': torch.FloatTensor((render_shape[1]/2, render_shape[0]/2)).cuda()}
    
    # Get mesh from human_gaussian neutral pose
    with torch.no_grad():
        mesh_neutral_pose, _, _, _ = tester.model.module.human_gaussian.get_neutral_pose_human(use_id_info=True)
    
    # Calculate the center point of the mesh in world coordinates (before translation)
    # The mesh will be centered, and we'll rotate the camera around it
    at_point_world = mesh_neutral_pose.mean(0).cpu()  # Center of mesh in world space
    print(f"Mesh center (world): {at_point_world.numpy()}")

    save_path = './neutral_pose'
    os.makedirs(save_path, exist_ok=True)
    view_num = 50
    
    # Calculate a reasonable distance based on mesh size
    mesh_size = torch.sqrt(torch.sum((mesh_neutral_pose.max(0)[0] - mesh_neutral_pose.min(0)[0])**2)).item()
    # Use distance that shows partial body (closer = more zoomed in)
    # Adjust this multiplier to control zoom: smaller = closer/zoomed in, larger = further/zoomed out
    base_dist = mesh_size * 1.2  # Start with distance slightly larger than mesh size
    
    # For partial body view, use a closer distance (smaller multiplier)
    # This will make the camera closer, showing only part of the body
    partial_view_dist = base_dist * 0.7  # 70% of base distance = closer view
    
    print(f"Mesh size: {mesh_size:.3f}, Base distance: {base_dist:.3f}, Using distance: {partial_view_dist:.3f}")
    
    for i in range(view_num):
        azim = math.pi + math.pi*2*i/view_num # azim angle of the camera
        elev = -math.pi/6 
        # Use calculated distance for partial body view
        # Distance must be positive!
        dist = partial_view_dist
        
        # Get camera-to-world transform from look_at_view_transform
        R_c2w, t_c2w = look_at_view_transform(dist=dist, elev=elev, azim=azim, degrees=False, at=at_point_world[None,:], up=((0,1,0),)) 
        
        # Convert from camera-to-world to world-to-camera (view matrix)
        # look_at_view_transform returns: R_c2w (camera-to-world rotation), t_c2w (camera position in world)
        # We need: R_w2c (world-to-camera rotation), t_w2c (translation for view matrix)
        R_c2w = R_c2w[0].float()  # Remove batch dimension, ensure float
        t_c2w = t_c2w[0].float()   # Remove batch dimension, ensure float
        
        # World-to-camera rotation is inverse (transpose) of camera-to-world
        R_w2c = R_c2w.inverse()  # or R_c2w.transpose(-2, -1) for rotation matrices
        # World-to-camera translation: transform camera position to camera space
        t_w2c = -torch.matmul(R_w2c, t_c2w.unsqueeze(1)).squeeze(1)
        
        # Ensure R is 3x3 and t is 3D, move to CUDA
        R_w2c = R_w2c.cuda()
        t_w2c = t_w2c.cuda()
        
        # Ensure proper shape: R should be (3, 3), t should be (3,)
        if R_w2c.dim() != 2 or R_w2c.shape != (3, 3):
            R_w2c = R_w2c.reshape(3, 3)
        if t_w2c.dim() != 1 or t_w2c.shape[0] != 3:
            t_w2c = t_w2c.reshape(3)
        
        # Use the zoomed focal length for partial body view
        cam_param_rot = {
            'R': R_w2c, 
            't': t_w2c, 
            'focal': cam_param['focal'], 
            'princpt': cam_param['princpt']
        }
        
        # Debug: print camera parameters for first few frames
        if i < 3:
            print(f"Frame {i}: azim={azim:.3f} rad ({azim*180/math.pi:.1f} deg)")
            print(f"  R_w2c shape: {R_w2c.shape}, t_w2c: {t_w2c.cpu().numpy()}")
            print(f"  Camera position (world): {t_c2w.numpy()}")

        with torch.no_grad():
            human_asset, human_asset_refined, human_offset, mesh_neutral_pose = tester.model.module.human_gaussian(sam3d_param, cam_param_rot)
            human_render = tester.model.module.gaussian_renderer(human_asset, render_shape, cam_param_rot)
        cv2.imwrite(osp.join(save_path, str(i) + '.png'), human_render['img'].cpu().numpy().transpose(1,2,0)[:,:,::-1]*255)
    
    xyz = human_asset['mean_3d']
    rgb = human_asset['rgb'].cpu() * 255
    vertex_num = xyz.shape[0]
    with open(osp.join(save_path, 'rgb.txt'), 'w') as f:
        for i in range(vertex_num):
            f.write(str(float(xyz[i][0])) + ' ' + str(float(xyz[i][1])) + ' ' + str(float(xyz[i][2])) + ' ' + str(float(rgb[i][0])) + ' ' + str(float(rgb[i][1])) + ' ' + str(float(rgb[i][2])) + '\n')

if __name__ == "__main__":
    main()
