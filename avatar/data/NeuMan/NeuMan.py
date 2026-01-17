import numpy as np
import torch
import torch.utils.data
import cv2
import os.path as osp
from glob import glob
from config import cfg
from utils.sam import sam_3d
from utils.preprocessing import load_img, get_bbox 
from utils.transforms import transform_joint_to_other_db
from pytorch3d.transforms import quaternion_to_matrix
import json
from sklearn.decomposition import PCA

class NeuMan(torch.utils.data.Dataset):
    def __init__(self, transform, data_split):
        self.data_split = data_split
        # Use subject_id from config to construct the data path
        # Check if custom dataset root is provided, otherwise use default path
        if hasattr(cfg, 'custom_dataset_root') and cfg.custom_dataset_root is not None:
            # If custom_dataset_root is provided, use it (for backward compatibility)
            base_path = cfg.custom_dataset_root
            if cfg.subject_id:
                self.root_path = osp.join(base_path, cfg.subject_id)
            else:
                self.root_path = base_path
        else:
            # Default NeuMan path
            self.root_path = osp.join('/data1/datasets/AnimatableHuman/NeuMan/preprocessed/NeuMan', cfg.subject_id)
        self.transform = transform
        self.cam_params, self.img_paths, self.mask_paths, self.kpts, self.sam3d_params, self.scene, self.frame_idx_list = self.load_data()
        self.load_id_info()
        self.cam_dist = self.get_cam_dist()

    def load_data(self):

        # read split file
        if cfg.fit_pose_to_test:
            split_path = osp.join(self.root_path, 'test_split.txt')
        else:
            split_path = osp.join(self.root_path, 'train_split.txt')
        with open(split_path) as f:
            frame_idx_list = [int(x[:-5]) for x in f.readlines()]

        # load cameras
        cam_params = {}
        with open(osp.join(self.root_path, 'sparse', 'cameras.txt')) as f:
            lines = f.readlines()
        for line in lines:
            if line[0] == '#':
                continue
            splitted = line.split()
            _, _, width, height, focal_x, focal_y, princpt_x, princpt_y = splitted
        focal = np.array((float(focal_x), float(focal_y)), dtype=np.float32) # shared across all frames
        princpt = np.array((float(princpt_x), float(princpt_y)), dtype=np.float32) # shared across all frames
        with open(osp.join(self.root_path, 'sparse', 'images.txt')) as f:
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

        # load image paths
        img_paths = {}
        img_path_list = glob(osp.join(self.root_path, 'images', '*.png'))
        for img_path in img_path_list:
            frame_idx = int(img_path.split('/')[-1][:-4])
            img_paths[frame_idx] = img_path
 
        # load mask paths
        mask_paths = {}
        mask_path_list = glob(osp.join(self.root_path, 'masks', '*.png'))
        for mask_path in mask_path_list:
            frame_idx = int(mask_path.split('/')[-1][:-4])
            mask_paths[frame_idx] = mask_path

        # load keypoints
        kpts = {}
        kpt_path_list = glob(osp.join(self.root_path, 'keypoints_whole_body', '*.json'))
        for kpt_path in kpt_path_list:
            frame_idx = int(kpt_path.split('/')[-1][:-5])
            with open(kpt_path) as f:
                kpts[frame_idx] = np.array(json.load(f), dtype=np.float32)

        # load sam3d parameters from .pth file
        sam3d_params = {}
        sam3d_results_path = osp.join(self.root_path, 'sam3d', 'mhr_results.pth')
        
        if sam3d_results_path and osp.exists(sam3d_results_path):
            print(f"Loading SAM 3D results from {sam3d_results_path}")
            try:
                # Load with memory mapping if possible to reduce memory usage
                import gc
                data = torch.load(sam3d_results_path, map_location='cpu', weights_only=False)
                
                # The .pth file has structure: {'metadata': ..., 'results': {...}, 'failed_images': ...}
                # 'results' contains image filenames as keys (e.g., '00000.png')
                # Each result has: {'image_path': ..., 'num_people': ..., 'results': [list of person results]}
                results_dict = data.get('results', {})
                
                # Helper function to convert tensor/array to numpy
                def to_numpy(val):
                    if isinstance(val, torch.Tensor):
                        result = val.cpu().numpy().astype(np.float32)
                        del val  # Free memory
                        return result
                    elif isinstance(val, np.ndarray):
                        return val.astype(np.float32)
                    else:
                        return np.array(val, dtype=np.float32)
                
                processed_count = 0
                for image_filename, image_result in results_dict.items():
                    # Skip non-image keys like 'metadata'
                    if image_filename in ['metadata', 'failed_images']:
                        continue
                    
                    # Extract frame index from filename (e.g., '00000.png' -> 0)
                    try:
                        frame_idx = int(image_filename.split('.')[0])
                    except (ValueError, AttributeError):
                        # If filename doesn't match expected format, skip
                        continue
                    
                    # Get the nested results (list of detected people)
                    nested_results = image_result.get('results', [])
                    if not nested_results or len(nested_results) == 0:
                        continue
                    
                    # Use the first person's result (assuming single person per image)
                    person_result = nested_results[0]
                    
                    # Convert to format expected by SAM3DParamDict
                    sam3d_output = {}
                    
                    # Extract common SAM 3D output keys
                    if 'pred_vertices' in person_result:
                        sam3d_output['pred_vertices'] = to_numpy(person_result['pred_vertices'])
                    elif 'vertices' in person_result:
                        sam3d_output['pred_vertices'] = to_numpy(person_result['vertices'])
                    
                    if 'pred_keypoints_3d' in person_result:
                        sam3d_output['pred_keypoints_3d'] = to_numpy(person_result['pred_keypoints_3d'])
                    elif 'pred_joint_coords' in person_result:
                        sam3d_output['pred_joint_coords'] = to_numpy(person_result['pred_joint_coords'])
                    elif 'joints' in person_result:
                        sam3d_output['pred_keypoints_3d'] = to_numpy(person_result['joints'])
                    elif 'keypoints_3d' in person_result:
                        sam3d_output['pred_keypoints_3d'] = to_numpy(person_result['keypoints_3d'])
                    
                    if 'pred_pose_raw' in person_result:
                        sam3d_output['pred_pose_raw'] = to_numpy(person_result['pred_pose_raw'])
                    elif 'pose' in person_result:
                        sam3d_output['pred_pose_raw'] = to_numpy(person_result['pose'])
                    
                    if 'pred_cam_t' in person_result:
                        sam3d_output['pred_cam_t'] = to_numpy(person_result['pred_cam_t'])
                    elif 'trans' in person_result:
                        sam3d_output['pred_cam_t'] = to_numpy(person_result['trans'])
                    elif 'cam_t' in person_result:
                        sam3d_output['pred_cam_t'] = to_numpy(person_result['cam_t'])
                    
                    if 'global_rot' in person_result:
                        sam3d_output['global_rot'] = to_numpy(person_result['global_rot'])
                    
                    if 'body_pose_params' in person_result:
                        sam3d_output['body_pose_params'] = to_numpy(person_result['body_pose_params'])
                    
                    if 'hand_pose_params' in person_result:
                        sam3d_output['hand_pose_params'] = to_numpy(person_result['hand_pose_params'])
                    
                    if 'shape_params' in person_result:
                        sam3d_output['shape_params'] = to_numpy(person_result['shape_params'])
                    
                    if sam3d_output:  # Only add if we have some data
                        sam3d_params[frame_idx] = sam3d_output
                        processed_count += 1
                    
                    # Clean up to free memory
                    del person_result, nested_results, image_result
                    if processed_count % 100 == 0:
                        gc.collect()
                
                # Clean up the loaded data
                del data, results_dict
                gc.collect()
                
                # Ensure all numpy arrays are C-contiguous for better multiprocessing compatibility
                for frame_idx in sam3d_params:
                    for key, value in sam3d_params[frame_idx].items():
                        if isinstance(value, np.ndarray):
                            sam3d_params[frame_idx][key] = np.ascontiguousarray(value)
                
                print(f"Loaded SAM 3D parameters for {len(sam3d_params)} frames")
                print(f"Total memory used by SAM 3D params: ~{sum(np.prod(v.shape) * 4 for frame_data in sam3d_params.values() for v in frame_data.values() if isinstance(v, np.ndarray)) / 1024**2:.2f} MB")                
                shape_params_list = []
                for frame_idx, frame_data in sam3d_params.items():
                    if 'shape_params' in frame_data:
                        shape_params = frame_data['shape_params']
                        if isinstance(shape_params, np.ndarray):
                            shape_params_list.append(shape_params)
                
                if len(shape_params_list) > 0:
                    avg_shape_param = np.mean(shape_params_list, axis=0)
                    self.avg_shape_param = torch.FloatTensor(avg_shape_param)
                    print(f"Calculated average shape_param from {len(shape_params_list)} frames, shape: {avg_shape_param.shape}")
                else:
                    self.avg_shape_param = None
                    print("Warning: No shape_params found in SAM 3D results, cannot calculate average")
                
                pose_params_list = []
                for frame_idx, frame_data in sam3d_params.items():
                    if 'body_pose_params' in frame_data:
                        pose = frame_data['body_pose_params']
                        if isinstance(pose, np.ndarray):
                            if pose.ndim > 1:
                                pose = pose.flatten()
                            pose_params_list.append(pose)
                
                if len(pose_params_list) > 0:
                    all_poses = np.stack(pose_params_list)
                    pose_dim = all_poses.shape[1]
                    pca_dim = 4
                    print(f"Computing PCA on {len(all_poses)} poses of dimension {pose_dim}")
                    pca = PCA(n_components=pca_dim)
                    pca.fit(all_poses)
                    self.pose_pca_mean = torch.FloatTensor(pca.mean_)
                    self.pose_pca_components = torch.FloatTensor(pca.components_.T)
                    explained_var = pca.explained_variance_ratio_.sum()
                    print(f"PCA explained variance: {explained_var:.4f} ({explained_var*100:.2f}%)")
                else:
                    print("Warning: No body_pose_params found for PCA, using identity projection")
                    self.pose_pca_mean = None
                    self.pose_pca_components = None
            except Exception as e:
                print(f"Error loading SAM 3D results from {sam3d_results_path}: {e}")
                import traceback
                traceback.print_exc()
                self.avg_shape_param = None
                self.pose_pca_mean = None
                self.pose_pca_components = None
        else:
            print(f"Warning: SAM 3D results file not found at {sam3d_results_path}")
            print("SAM 3D parameters will be None. Please provide the mhr_results.pth file.")
            self.avg_shape_param = None
            self.pose_pca_mean = None
            self.pose_pca_components = None

        # load point cloud of scene
        scene = []
        with open(osp.join(self.root_path, 'sparse', 'points3D.txt')) as f:
            lines = f.readlines()
        for line in lines:
            if line[0] == '#':
                continue
            splitted = line.split()
            xyz = torch.FloatTensor([float(splitted[1]), float(splitted[2]), float(splitted[3])])
            rgb = torch.FloatTensor([float(splitted[4]), float(splitted[5]), float(splitted[6])]) / 255
            scene.append(torch.cat((xyz, rgb)))
        scene = torch.stack(scene)
        is_valid = scene[:,2] < torch.quantile(scene[:,2], 0.95) # remove outliers
        scene = scene[is_valid,:]
        
        if self.data_split == 'train':
            frame_idx_list *= 100
        return cam_params, img_paths, mask_paths, kpts, sam3d_params, scene, frame_idx_list
    
    def load_id_info(self):
        # Load identity information for SAM 3D
        # SAM 3D uses a different parameter structure than SMPL-X
        sam3d_path = osp.join(self.root_path, 'sam3d')
        
        # Try to load SAM 3D identity parameters if available
        shape_param = None
        face_offset = None
        joint_offset = None
        
        if osp.exists(sam3d_path):
            shape_param_path = osp.join(sam3d_path, 'shape_param.json')
            if osp.exists(shape_param_path):
                with open(shape_param_path) as f:
                    shape_param = torch.FloatTensor(json.load(f))
            
            face_offset_path = osp.join(sam3d_path, 'face_offset.json')
            if osp.exists(face_offset_path):
                with open(face_offset_path) as f:
                    face_offset = torch.FloatTensor(json.load(f))
            
            joint_offset_path = osp.join(sam3d_path, 'joint_offset.json')
            if osp.exists(joint_offset_path):
                with open(joint_offset_path) as f:
                    joint_offset = torch.FloatTensor(json.load(f))
        
        # Initialize SAM 3D mesh info from loaded results if available
        if sam_3d is not None:
            # If vertex_num is not set, try to initialize from loaded SAM 3D results
            if sam_3d.vertex_num is None:
                if len(self.sam3d_params) > 0:
                    # Get the first frame's vertices to determine mesh structure
                    first_frame_idx = min(self.sam3d_params.keys())
                    first_result = self.sam3d_params[first_frame_idx]
                    
                    if 'pred_vertices' in first_result:
                        vertices = first_result['pred_vertices']
                        if isinstance(vertices, np.ndarray):
                            sam_3d.vertex_num = vertices.shape[0]
                            # Store vertices for neutral pose
                            sam_3d._last_processed_vertices = torch.from_numpy(vertices).float()
                            print(f"Initialized SAM 3D vertex_num from loaded results: {sam_3d.vertex_num}")
                        elif isinstance(vertices, torch.Tensor):
                            sam_3d.vertex_num = vertices.shape[0]
                            sam_3d._last_processed_vertices = vertices.clone().float()
                            print(f"Initialized SAM 3D vertex_num from loaded results: {sam_3d.vertex_num}")
                else:
                    # Fallback: try to load model to get default mesh info
                    try:
                        if sam_3d.estimator is None:
                            sam_3d.load_model_MHR()
                        # If model loaded but vertex_num still None, use default
                        if sam_3d.vertex_num is None:
                            sam_3d.vertex_num = 10475  # Default SAM 3D vertex count
                            print(f"Using default SAM 3D vertex_num: {sam_3d.vertex_num}")
                    except Exception as e:
                        # Last resort: use default value
                        sam_3d.vertex_num = 10475
                        print(f"Warning: Could not initialize SAM 3D vertex_num, using default: {sam_3d.vertex_num}")
                
                # Try to get face information from model if available
                # If not available, we'll use the default from HumanGaussianSAM.init()
                if sam_3d.face is None:
                    # Try to load model to get face info, but don't fail if it doesn't work
                    try:
                        if sam_3d.estimator is None:
                            sam_3d.load_model_MHR()
                        if hasattr(sam_3d, 'model') and sam_3d.model is not None:
                            if hasattr(sam_3d.model, 'head_pose') and hasattr(sam_3d.model.head_pose, 'faces'):
                                sam_3d.faces = sam_3d.model.head_pose.faces.cpu().numpy()
                                sam_3d.face = sam_3d.faces
                                print(f"Initialized SAM 3D face from model")
                    except Exception as e:
                        print(f"Warning: Could not load SAM 3D model for face info: {e}")
                        print("Will use default face structure")
            
            # Set identity info for SAM 3D (similar interface to SMPL-X for compatibility)
            if hasattr(sam_3d, 'set_id_info'):
                sam_3d.set_id_info(shape_param=shape_param, face_offset=face_offset, joint_offset=joint_offset)
        else:
            print("Warning: sam_3d is None. SAM 3D functionality may not work properly.")
        
        # Note: SAM 3D doesn't use texture like FLAME, so we skip texture loading

    def __len__(self):
        return len(self.frame_idx_list)
    
    def __getitem__(self, idx):
        frame_idx = self.frame_idx_list[idx]

        # load image
        img = load_img(self.img_paths[frame_idx])
        img = self.transform(img.astype(np.float32))/255.

        # load mask
        mask = cv2.imread(self.mask_paths[frame_idx])[:,:,0,None] / 255.
        mask = self.transform((mask > 0.5).astype(np.float32))

        # get bbox from 2D keypoints
        joint_img = self.kpts[frame_idx][:,:2]
        joint_valid = (self.kpts[frame_idx][:,2:] > 0.5).astype(np.float32)
        bbox = get_bbox(joint_img, joint_valid[:,0])

        data = {'img': img, 'mask': mask, 'bbox': bbox, 'cam_param': self.cam_params[frame_idx], 'frame_idx': frame_idx}
        return data

    # get camera distribution of a scene
    def get_cam_dist(self):
        cam_pos_list = []
        for frame_idx in self.cam_params.keys():
            R, t = self.cam_params[frame_idx]['R'], self.cam_params[frame_idx]['t']
            cam_pos = np.dot(R.transpose(1,0), -t.reshape(3)).reshape(3)
            cam_pos_list.append(cam_pos)
        cam_pos_list = np.stack(cam_pos_list)
        
        cam_pos_mean = np.mean(cam_pos_list, 0)
        dist_max = np.max(np.sqrt(np.sum((cam_pos_list - cam_pos_mean[None,:])**2,1)))
        translate = torch.from_numpy(-cam_pos_mean).float()
        radius = torch.ones((1)).float() * float(dist_max) * 1.1
        return {'translate': translate, 'radius': radius}
