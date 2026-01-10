import argparse
import os
import os.path as osp
import torch
import numpy as np
import json
import cv2
from glob import glob
from tqdm import tqdm
from config import cfg
from base import Tester
from utils.sam import sam_3d

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', type=str, dest='subject_id')
    parser.add_argument('--test_epoch', type=str, dest='test_epoch')
    parser.add_argument('--motion_path', type=str, dest='motion_path')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory for rendered results. Will create output_dir/subject_id/mhr_results_output/ structure.')
    args = parser.parse_args()

    assert args.subject_id, "Please set subject ID"
    assert args.test_epoch, 'Test epoch is required.'
    assert args.motion_path, 'Motion path for the animation is required.'
    return args

def main():
    # argument parse and create log
    args = parse_args()
    cfg.set_args(args.subject_id, output_dir=args.output_dir)

    tester = Tester(args.test_epoch)

    # Check if motion_path is a .pth file - if so, load it directly
    motion_path = args.motion_path
    is_pth_file = motion_path.endswith('.pth')
    
    # Load SAM 3D parameters
    sam3d_params = {}
    
    if is_pth_file:
        # Load directly from the pth file provided as motion_path
        sam3d_results_path = motion_path
    else:
        # Load from dataset directory
        root_path = osp.join('..', 'data', cfg.dataset, 'data', cfg.subject_id)
        sam3d_results_path = osp.join(root_path, 'sam3d', 'mhr_results.pth')
    
    # Load SAM 3D parameters from mhr_results.pth file
    if osp.exists(sam3d_results_path):
        print(f"Loading SAM 3D results from {sam3d_results_path}")
        try:
            import gc
            data = torch.load(sam3d_results_path, map_location='cpu', weights_only=False)
            results_dict = data.get('results', {})
            
            def to_numpy(val):
                if isinstance(val, torch.Tensor):
                    return val.cpu().numpy().astype(np.float32)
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
            shape_params_list = []
            for frame_idx, frame_data in sam3d_params.items():
                if 'shape_params' in frame_data:
                    shape_params = frame_data['shape_params']
                    if isinstance(shape_params, np.ndarray):
                        shape_params_list.append(shape_params)
            
            avg_shape_param = None
            if len(shape_params_list) > 0:
                avg_shape_param_np = np.mean(shape_params_list, axis=0)
                avg_shape_param = torch.FloatTensor(avg_shape_param_np)
                print(f"Calculated average shape_param from {len(shape_params_list)} frames, shape: {avg_shape_param.shape}")
        except Exception as e:
            print(f"Error loading SAM 3D results: {e}")
            import traceback
            traceback.print_exc()
            if is_pth_file:
                raise  # If pth file was explicitly provided, raise error
            sam3d_params = {}
            avg_shape_param = None
    else:
        if is_pth_file:
            raise RuntimeError(f"PTH file not found: {sam3d_results_path}")
        print(f"Warning: SAM 3D results file not found at {sam3d_results_path}")
        print("Will try to load from motion_path if available.")
        sam3d_params = {}
        avg_shape_param = None
    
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
        
        if hasattr(sam_3d, 'set_id_info_MHR'):
            sam_3d.set_id_info_MHR(shape_param=shape_param, face_offset=None, joint_offset=None)
        elif hasattr(sam_3d, 'set_id_info'):
            sam_3d.set_id_info(shape_param=shape_param, face_offset=None, joint_offset=None)
        if shape_param is not None:
            sam_3d.shape_param = shape_param
    
    # Set attributes on tester object (needed for _make_model)
    tester.sam3d_params = sam3d_params if len(sam3d_params) > 0 else None
    tester.avg_shape_param = avg_shape_param
    tester._make_model()

    # Determine motion name and base directory
    if is_pth_file:
        motion_name = osp.basename(motion_path).replace('.pth', '')
        # Try to find the base directory (parent of sam3d folder)
        base_dir = osp.dirname(osp.dirname(motion_path))  # Go up from sam3d/mhr_results.pth
    else:
        if motion_path[-1] == '/':
            motion_name = motion_path[:-1].split('/')[-1]
        else:        
            motion_name = motion_path.split('/')[-1]
        base_dir = motion_path
    
    # Create output directory structure
    if args.output_dir is not None:
        # Use provided output_dir: output_dir/subject_id/mhr_results_output/
        output_base = osp.abspath(args.output_dir)
        subject_output_dir = osp.join(output_base, args.subject_id)
        output_dir = osp.join(subject_output_dir, 'mhr_results_output')
        video_output_path = osp.join(subject_output_dir, 'mhr_results.mp4')
        os.makedirs(output_dir, exist_ok=True)
    else:
        # Use default: current directory with motion_name
        output_dir = osp.join('.', motion_name + '_output')
        video_output_path = osp.join('.', motion_name + '.mp4')
        os.makedirs(output_dir, exist_ok=True)
    
    print(f"Saving output video to: {video_output_path}")
    print(f"Saving individual images to: {output_dir}/")
    
    # Get frame list from SAM 3D params
    if len(sam3d_params) > 0:
        frame_idx_list = sorted(sam3d_params.keys())
    else:
        # Fallback: try to get frames from motion path
        frame_files = glob(osp.join(base_dir, 'frames', '*.png'))
        if not frame_files:
            frame_files = glob(osp.join(base_dir, '*.png'))
        if frame_files:
            frame_idx_list = sorted([int(osp.basename(f).split('.')[0]) for f in frame_files])
        else:
            raise RuntimeError(f"Could not find frames. SAM 3D params: {len(sam3d_params)}, checked: {base_dir}")
    
    # Determine render shape - try to load an image or use default
    render_shape = (1024, 1024)  # Default
    if not is_pth_file:
        img_path = osp.join(base_dir, 'frames', str(frame_idx_list[0]) + '.png')
        if osp.exists(img_path):
            render_shape = cv2.imread(img_path).shape[:2]
    elif len(sam3d_params) > 0:
        # Try to infer from dataset directory
        dataset_img_path = osp.join('..', 'data', cfg.dataset, 'data', cfg.subject_id, 'frames', str(frame_idx_list[0]) + '.png')
        if osp.exists(dataset_img_path):
            render_shape = cv2.imread(dataset_img_path).shape[:2]
    video_out = cv2.VideoWriter(video_output_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (render_shape[1], render_shape[0]))
    
    for frame_idx in tqdm(frame_idx_list):
        # Load camera parameters
        # First try to get from pth file if available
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
                    cam_param = {k: torch.FloatTensor(v).cuda() for k,v in json.load(f).items()}
            else:
                # Use default camera if not found
                cam_param = {
                    'R': torch.eye(3).float().cuda(),
                    't': torch.zeros((3)).float().cuda(),
                    'focal': torch.FloatTensor([1500, 1500]).cuda(),
                    'princpt': torch.FloatTensor([render_shape[1]/2, render_shape[0]/2]).cuda()
                }
        
        # Get SAM 3D parameters for this frame
        if frame_idx in sam3d_params:
            sam3d_result = sam3d_params[frame_idx]
            # Convert to torch tensors and create sam3d_param dict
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
            
            if 'scale_params' in sam3d_result:
                sam3d_param['scale_params'] = torch.from_numpy(sam3d_result['scale_params']).float().cuda()
            else:
                num_scale_comps = tester.model.module.human_gaussian.mhr_head.num_scale_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 28
                sam3d_param['scale_params'] = torch.zeros((num_scale_comps,)).float().cuda()
            
            if 'shape_params' in sam3d_result:
                sam3d_param['shape_params'] = torch.from_numpy(sam3d_result['shape_params']).float().cuda()
            else:
                num_shape_comps = tester.model.module.human_gaussian.mhr_head.num_shape_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 45
                sam3d_param['shape_params'] = torch.zeros((num_shape_comps,)).float().cuda()
            
            if 'pred_cam_t' in sam3d_result:
                sam3d_param['trans'] = torch.from_numpy(sam3d_result['pred_cam_t']).float().cuda()
            elif 'trans' in sam3d_result:
                sam3d_param['trans'] = torch.from_numpy(sam3d_result['trans']).float().cuda()
            else:
                sam3d_param['trans'] = torch.zeros((3,)).float().cuda()
            
            # Expression params (zero for now, can be loaded if available)
            num_face_comps = tester.model.module.human_gaussian.mhr_head.num_face_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 72
            sam3d_param['expr_params'] = torch.zeros((num_face_comps,)).float().cuda()
        else:
            # Fallback: create neutral pose parameters
            num_scale_comps = tester.model.module.human_gaussian.mhr_head.num_scale_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 28
            num_shape_comps = tester.model.module.human_gaussian.mhr_head.num_shape_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 45
            num_face_comps = tester.model.module.human_gaussian.mhr_head.num_face_comps if hasattr(tester.model.module.human_gaussian, 'mhr_head') else 72
            
            sam3d_param = {
                'global_rot': torch.zeros((3,)).float().cuda(),
                'body_pose_params': torch.zeros((130,)).float().cuda(),
                'hand_pose_params': torch.zeros((108,)).float().cuda(),
                'scale_params': torch.zeros((num_scale_comps,)).float().cuda(),
                'shape_params': torch.zeros((num_shape_comps,)).float().cuda(),
                'expr_params': torch.zeros((num_face_comps,)).float().cuda(),
                'trans': torch.zeros((3,)).float().cuda(),
            }

        # forward
        with torch.no_grad():
            human_asset, human_asset_refined, human_offset, mesh_neutral_pose = tester.model.module.human_gaussian(sam3d_param, cam_param)
            human_render = tester.model.module.gaussian_renderer(human_asset, render_shape, cam_param)
       
        # Get rendered image
        render = (human_render['img'].cpu().numpy().transpose(1,2,0)[:,:,::-1]*255).copy().astype(np.uint8)
       
        out = cv2.putText(render.copy(), str(frame_idx), (int(render.shape[1]*0.05), int(render.shape[0]*0.05)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2, 2)
        video_out.write(out)        
        cv2.imwrite(osp.join(output_dir, f'{frame_idx:05d}.png'), out)
    
    video_out.release()
    print(f"Animation complete! Video saved to: {video_output_path}")
    print(f"Individual frames saved to: {output_dir}/")
    
if __name__ == "__main__":
    main()
