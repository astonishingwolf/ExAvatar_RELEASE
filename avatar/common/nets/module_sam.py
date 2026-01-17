import os
import os.path as osp
import sys
import glob
common_dir = osp.dirname(osp.dirname(osp.abspath(__file__)))
import sys
sys.path.insert(0, common_dir)
main_dir = osp.join(osp.dirname(common_dir), 'main')
sys.path.insert(0, main_dir)

import torch
import torch.nn as nn
from torch.nn import functional as F
import math
import numpy as np
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix, matrix_to_quaternion
from pytorch3d.ops import knn_points
from pytorch3d.structures import Meshes
from utils.transforms import eval_sh, RGB2SH, SH2RGB, get_fov, get_view_matrix, get_proj_matrix
from utils.sam import sam_3d, SAM3D_CHECKPOINT_PATH, SAM3D_MHR_PATH
from sam_3d_body import SAM3DBodyEstimator
import tinycudann as tcnn

from diff_gaussian_rasterization_depth import GaussianRasterizationSettings, GaussianRasterizer
from nets.layer import make_linear_layers
from pytorch3d.structures import Meshes
from config import cfg
import numpy as np
from sam_3d_body.models.heads import build_head

os.environ['TORCH_USE_CUDA_DSA'] = '1'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

try:
    from .gs_layer import GSLayer
except ImportError:
    from nets.gs_layer import GSLayer

def cat_params_to_optimizer(params_new, optimizer):
    optimizable_params = {}
    for group in optimizer.param_groups:
        if group['name'] not in params_new:
            continue
        param_new = params_new[group['name']]
        stored_state = optimizer.state.get(group['params'][0], None)
        if stored_state is not None:
            stored_state['exp_avg'] = torch.cat((stored_state['exp_avg'], torch.zeros_like(param_new)))
            stored_state['exp_avg_sq'] = torch.cat((stored_state['exp_avg_sq'], torch.zeros_like(param_new)))
            del optimizer.state[group['params'][0]]
            group['params'][0] = nn.Parameter(torch.cat((group['params'][0], param_new)).requires_grad_(True))
            optimizer.state[group['params'][0]] = stored_state
            optimizable_params[group['name']] = group['params'][0]
        else:
            group['params'][0] = nn.Parameter(torch.cat((group['params'][0], param_new)).requires_grad_(True))
            optimizable_params[group['name']] = group['params'][0]
    return optimizable_params

def prune_params_from_optimizer(param_names, is_valid, optimizer):
    optimizable_params = {}
    for group in optimizer.param_groups:
        if group['name'] not in param_names:
            continue
        stored_state = optimizer.state.get(group['params'][0], None)
        if stored_state is not None:
            stored_state['exp_avg'] = stored_state['exp_avg'][is_valid]
            stored_state['exp_avg_sq'] = stored_state['exp_avg_sq'][is_valid]
            del optimizer.state[group['params'][0]]
            group['params'][0] = nn.Parameter(group['params'][0][is_valid].requires_grad_(True))
            optimizer.state[group['params'][0]] = stored_state
            optimizable_params[group['name']] = group['params'][0]
        else:
            group['params'][0] = nn.Parameter(group['params'][0][is_valid].requires_grad_(True))
            optimizable_params[group['name']] = group['params'][0]
    return optimizable_params

def replace_param_from_optimizer(param, name, optimizer):
    for group in optimizer.param_groups:
        if group['name'] == name:
            stored_state = optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state['exp_avg'] = torch.zeros_like(param)
                stored_state['exp_avg_sq'] = torch.zeros_like(param)
                del optimizer.state[group['params'][0]]
            group['params'][0] = nn.Parameter(param.requires_grad_(True))
            if stored_state is not None:
                optimizer.state[group['params'][0]] = stored_state
            return {name: group['params'][0]}
    return {}

from nets.config_utils import load_hash_config

hash_cfg = load_hash_config()

class HashGrid_w_pose(nn.Module):
    def __init__(self, device='cuda'):  
        super(HashGrid_w_pose, self).__init__()
        self.device = device
        # Encode pose (4D PCA), position (3D), and normal (3D) separately
        # Use float32 precision to match GSLayer expectations
        self.pose_encoding = tcnn.Encoding(4, hash_cfg["encoding"], dtype=torch.float32)
        self.position_encoding = tcnn.Encoding(3, hash_cfg["encoding"], dtype=torch.float32)
        self.normal_encoding = tcnn.Encoding(3, hash_cfg["encoding"], dtype=torch.float32)
        self.n_output_dims = (self.pose_encoding.n_output_dims + 
                              self.position_encoding.n_output_dims + 
                              self.normal_encoding.n_output_dims)

    def forward(self, pose, position, normal) -> torch.Tensor:
        pose_encoded = self.pose_encoding(pose)
        position_encoded = self.position_encoding(position)
        normal_encoded = self.normal_encoding(normal)
        
        # Concatenate all encoded features
        encoded_features = torch.cat((pose_encoded, position_encoded, normal_encoded), dim=1)
        
        return encoded_features

class SceneGaussian(nn.Module):
    def __init__(self):
        super().__init__()
    
    def init_from_point_cloud(self, xyz, rgb, cam_dist):

        xyz, rgb = xyz.cuda(), rgb.cuda()
        point_num = xyz.shape[0]
        points = knn_points(xyz[None,:,:], xyz[None,:,:], K=4, return_nn=True)
        dist = torch.sum((xyz[:,None,:] - points.knn[0,:,1:,:])**2,2).mean(1).clamp_min(0.0000001)
        scale = torch.log(torch.sqrt(dist))[:,None].repeat(1,3)
        rotation = matrix_to_rotation_6d(torch.eye(3)[None,:,:].repeat(point_num,1,1).float().cuda())
        feature = torch.zeros((point_num, (cfg.max_sh_degree+1)**2, 3)).float().cuda()
        feature[:,0,:] = RGB2SH(rgb)
        opacity = torch.log(0.1 * torch.ones((point_num,1)).float().cuda() / 0.9)
        
        self.register_buffer('point_num', torch.LongTensor([point_num]).cuda())
        self.mean = nn.Parameter(xyz)
        self.scale = nn.Parameter(scale)
        self.rotation = nn.Parameter(rotation)
        self.feature_dc = nn.Parameter(feature[:,0:1,:])
        self.feature_rest = nn.Parameter(feature[:,1:,:])
        self.opacity = nn.Parameter(opacity)

        self.register_buffer('active_sh_degree', torch.zeros((1)).float().cuda())
        self.register_buffer('radius_max', torch.zeros((point_num)).float().cuda())
        self.register_buffer('xyz_grad_accum', torch.zeros((point_num,1)).float().cuda())
        self.register_buffer('track_cnt', torch.zeros((point_num,1)).float().cuda())
        self.register_buffer('cam_dist_trans', cam_dist['translate'].cuda())
        self.register_buffer('cam_dist_radius', cam_dist['radius'].cuda())

    def init_from_point_num(self, point_num):

        point_num = int(point_num)
        self.register_buffer('point_num', torch.LongTensor([point_num]).cuda())
        self.mean = nn.Parameter(torch.zeros((point_num,3)).float().cuda())
        self.scale = nn.Parameter(torch.zeros((point_num,3)).float().cuda())
        self.rotation = nn.Parameter(torch.zeros((point_num,6)).float().cuda())
        self.feature_dc = nn.Parameter(torch.zeros((point_num,1,3)).float().cuda())
        self.feature_rest = nn.Parameter(torch.zeros((point_num,(cfg.max_sh_degree+1)**2-1,3)).float().cuda())
        self.opacity = nn.Parameter(torch.zeros((point_num,1)).float().cuda())
        self.register_buffer('active_sh_degree', torch.zeros((1)).float().cuda())
        self.register_buffer('radius_max', torch.zeros((point_num)).float().cuda())
        self.register_buffer('xyz_grad_accum', torch.zeros((point_num,1)).float().cuda())
        self.register_buffer('track_cnt', torch.zeros((point_num,1)).float().cuda())
        self.register_buffer('cam_dist_trans', torch.zeros((3)).float().cuda())
        self.register_buffer('cam_dist_radius', torch.zeros((1)).float().cuda())
  
    def get_optimizable_params(self):

        return [
            {'params': [self.mean], 'name': 'mean_scene', 'lr': cfg.position_lr_init * float(self.cam_dist_radius)},
            {'params': [self.feature_dc], 'name': 'feature_dc_scene', 'lr': cfg.feature_lr},
            {'params': [self.feature_rest], 'name': 'feature_rest_scene', 'lr': cfg.feature_lr / 20.0},
            {'params': [self.opacity], 'name': 'opacity_scene', 'lr': cfg.opacity_lr},
            {'params': [self.scale], 'name': 'scale_scene', 'lr': cfg.scale_lr},
            {'params': [self.rotation], 'name': 'rotation_scene', 'lr': cfg.rotation_lr}
        ]

    def set_sh_degree(self, itr):

        self.active_sh_degree[:] = min(itr // cfg.increase_sh_degree_interval, cfg.max_sh_degree)

    def track_stats(self, mean_2d_grad, do_update):

        self.xyz_grad_accum[do_update,:] += torch.norm(mean_2d_grad[do_update,:2], dim=1, keepdim=True)
        self.track_cnt[do_update,:] += 1

    def densify_and_prune(self, screen_size_max, optimizer):

        grad_track = torch.nan_to_num(self.xyz_grad_accum / self.track_cnt)
        self._clone_points(grad_track, optimizer)
        self._split_points(grad_track, optimizer)
        do_prune = (torch.sigmoid(self.opacity) < cfg.opacity_min)[:,0]
        if screen_size_max:
            big_points_vs = self.radius_max > screen_size_max
            big_points_ws = torch.max(torch.exp(self.scale), 1).values > 0.1 * self.cam_dist_radius
            do_prune = torch.logical_or(torch.logical_or(do_prune, big_points_vs), big_points_ws)
        self._prune_points(do_prune, optimizer)
        torch.cuda.empty_cache()

    def _clone_points(self, grad, optimizer):

        mask = (grad[:,0] >= cfg.densify_grad_thr) & (torch.max(torch.exp(self.scale), 1).values <= cfg.dense_percent_thr*self.cam_dist_radius)
        self._densify(self.mean[mask], self.feature_dc[mask], self.feature_rest[mask], self.opacity[mask], self.scale[mask], self.rotation[mask], optimizer)

    def _split_points(self, grad, optimizer, split_factor=2):

        padded_grad = torch.zeros((int(self.point_num))).float().cuda()
        padded_grad[:grad.shape[0]] = grad[:,0]
        mask = (padded_grad >= cfg.densify_grad_thr) & (torch.max(torch.exp(self.scale), 1).values > cfg.dense_percent_thr*self.cam_dist_radius)
        std = torch.exp(self.scale)[mask,:].repeat(split_factor,1)
        samples = torch.normal(mean=torch.zeros((std.shape[0],3)).float().cuda(), std=std)
        rotation = rotation_6d_to_matrix(self.rotation[mask,:]).repeat(split_factor,1,1)
        mean_new = torch.bmm(rotation, samples[:,:,None])[:,:,0] + self.mean[mask,:].repeat(split_factor,1)
        scale_new = torch.log(torch.exp(self.scale)[mask,:].repeat(split_factor,1) / (0.8*split_factor))
        rotation_new = self.rotation[mask,:].repeat(split_factor,1)
        feature_dc_new = self.feature_dc[mask,:,:].repeat(split_factor,1,1)
        feature_rest_new = self.feature_rest[mask,:,:].repeat(split_factor,1,1)
        opacity_new = self.opacity[mask,:].repeat(split_factor,1)
        self._densify(mean_new, feature_dc_new, feature_rest_new, opacity_new, scale_new, rotation_new, optimizer)
        self._prune_points(torch.cat((mask, torch.zeros((mean_new.shape[0])).cuda().bool())), optimizer)

    def _densify(self, mean, feature_dc, feature_rest, opacity, scale, rotation, optimizer):

        optimizable_params = cat_params_to_optimizer({
            'mean_scene': mean, 'feature_dc_scene': feature_dc, 'feature_rest_scene': feature_rest,
            'opacity_scene': opacity, 'scale_scene': scale, 'rotation_scene': rotation
        }, optimizer)
        self.point_num[:] = optimizable_params['mean_scene'].shape[0]
        self.mean = optimizable_params['mean_scene']
        self.feature_dc = optimizable_params['feature_dc_scene']
        self.feature_rest = optimizable_params['feature_rest_scene']
        self.opacity = optimizable_params['opacity_scene']
        self.scale = optimizable_params['scale_scene']
        self.rotation = optimizable_params['rotation_scene']
        self.radius_max = torch.zeros((int(self.point_num))).float().cuda()
        self.xyz_grad_accum = torch.zeros((int(self.point_num),1)).float().cuda()
        self.track_cnt = torch.zeros((int(self.point_num),1)).float().cuda()

    def _prune_points(self, do_prune, optimizer):

        is_valid = ~do_prune
        optimizable_params = prune_params_from_optimizer(
            ['mean_scene', 'feature_dc_scene', 'feature_rest_scene', 'opacity_scene', 'scale_scene', 'rotation_scene'],
            is_valid, optimizer)
        self.point_num[:] = optimizable_params['mean_scene'].shape[0]
        self.mean = optimizable_params['mean_scene']
        self.feature_dc = optimizable_params['feature_dc_scene']
        self.feature_rest = optimizable_params['feature_rest_scene']
        self.opacity = optimizable_params['opacity_scene']
        self.scale = optimizable_params['scale_scene']
        self.rotation = optimizable_params['rotation_scene']
        self.radius_max = self.radius_max[is_valid]
        self.xyz_grad_accum = self.xyz_grad_accum[is_valid]
        self.track_cnt = self.track_cnt[is_valid]

    def reset_opacity(self, optimizer):

        opacity_new = torch.log(torch.minimum(torch.sigmoid(self.opacity), torch.ones_like(self.opacity)*0.01) / 0.99)
        optimizable_params = replace_param_from_optimizer(opacity_new, 'opacity_scene', optimizer)
        self.opacity = optimizable_params['opacity_scene']
 
    def forward(self, cam_param):

        mean_3d = self.mean
        opacity = torch.sigmoid(self.opacity)
        scale = torch.exp(self.scale)
        rotation = matrix_to_quaternion(rotation_6d_to_matrix(self.rotation))
        sh = torch.cat((self.feature_dc, self.feature_rest),1).permute(0,2,1)
        cam_pos = torch.matmul(torch.inverse(cam_param['R']), -cam_param['t'].view(3,1)).view(1,3)
        view_dir = F.normalize(mean_3d - cam_pos, p=2, dim=1)
        rgb = torch.clamp_min(eval_sh(self.active_sh_degree, sh, view_dir) + 0.5, 0.0)
        return {'mean_3d': mean_3d, 'opacity': opacity, 'scale': scale, 'rotation': rotation, 'rgb': rgb}


class HumanGaussianSAM(nn.Module):

    def __init__(self, avg_shape_param=None):
        super().__init__()
        
        if sam_3d.model is None or sam_3d.model_cfg is None:
            checkpoint_path, mhr_path = self._find_checkpoint_paths()
            sam_3d.load_model_MHR(checkpoint_path=checkpoint_path, mhr_path=mhr_path)
            if sam_3d.model is None or sam_3d.model_cfg is None:
                self._load_from_huggingface()
        
        self._init_mhr_head()

        self.triplane = nn.Parameter(torch.zeros((3,*cfg.triplane_shape)).float().cuda())
        self.body_pose_dim = 133
        self.pose_pca_dim = 4
        tri_feat_dim = cfg.triplane_shape[0] * 3
        triplane_bbox_min = (-0.7185, -0.0869, -0.1587)
        triplane_bbox_max = (0.7185, 1.8126, 0.2759)

        self.register_buffer('_triplane_bbox_min', torch.tensor(triplane_bbox_min, dtype=torch.float32))
        self.register_buffer('_triplane_bbox_max', torch.tensor(triplane_bbox_max, dtype=torch.float32))
        
        self.gs_decoder_base = GSLayer(
            in_channels=tri_feat_dim, 
            use_rgb=True,
            n_layers=2, 
            hidden_channels=128,
            clip_scaling=0.8, 
            init_scaling=-5.0,
            init_density=0.99,
            sh_degree=0,
            xyz_offset=True,
            restrict_offset=True,
            xyz_offset_max_step=0.1,
            fix_opacity=True,
            fix_rotation=True,
            isotropic_gaussians=False,
            use_fine_feat=False,
            do_initialize=True,
        )
        
        # Initialize hash grid for encoding pose, position, and normal
        self.hash_grid = HashGrid_w_pose(device='cuda')
        # Calculate output dimension: pose (4D) + position (3D) + normal (3D) all encoded
        # Each encoding outputs n_levels * n_features_per_level = 16 * 2 = 32 dims
        refined_feat_dim = self.hash_grid.n_output_dims

        self.gs_decoder_refined = GSLayer(
            in_channels=refined_feat_dim,
            use_rgb=True,
            n_layers=2, 
            hidden_channels=128,
            clip_scaling=None, 
            init_scaling=-5.0,
            init_density=0.99,
            sh_degree=0,
            xyz_offset=True,
            restrict_offset=True,
            xyz_offset_max_step=0.1,
            fix_opacity=True,
            fix_rotation=True,
            isotropic_gaussians=False,
            use_fine_feat=False,
            do_initialize=True,
        )

        init_shape = avg_shape_param.cuda()
        self.shape_param = nn.Parameter(init_shape.float())     
        self.joint_offset = nn.Parameter(torch.zeros((sam_3d.joint_num, 3)).float().cuda())
        self.joint_offset.requires_grad = False
        
        self.pose_pca_mean = None
        self.pose_pca_components = None
        self.neutral_position = None
        self.neutral_normal = None

    def load_pretrained_checkpoints(self, triplane_path, gslayer_checkpoint_path):
        device = next(self.parameters()).device
        expected_shape = (3, cfg.triplane_shape[0], cfg.triplane_shape[1], cfg.triplane_shape[2])
        
        if triplane_path:
            print(f"Loading triplane from {triplane_path}")
            ckpt = torch.load(triplane_path, map_location=device, weights_only=False)
            triplane_data = ckpt.get('triplane') if isinstance(ckpt, dict) else ckpt
            if triplane_data is None and isinstance(ckpt, dict):
                triplane_keys = [k for k in ckpt.keys() if 'triplane' in k and not isinstance(ckpt[k], dict)]
                triplane_data = ckpt[triplane_keys[0]] if triplane_keys else None
            
            if triplane_data is None:
                print("Warning: Could not find triplane data in checkpoint.")
            else:
                if triplane_data.dim() == 5 and triplane_data.shape[0] == 1:
                    triplane_data = triplane_data.squeeze(0)
                if triplane_data.shape != expected_shape:
                    raise ValueError(f"Triplane shape mismatch: got {triplane_data.shape}, expected {expected_shape}")
                with torch.no_grad():
                    self.triplane.data = triplane_data.float()
                print(f"Successfully loaded triplane with shape {self.triplane.shape}")
        else:
            print("No triplane checkpoint path provided, using random initialization.")
        
        if gslayer_checkpoint_path:
            print(f"Loading GSLayer weights from {gslayer_checkpoint_path}")
            ckpt = torch.load(gslayer_checkpoint_path, map_location=device, weights_only=False)
            if not isinstance(ckpt, dict):
                print("Warning: GSLayer checkpoint is not a dictionary, skipping.")
                return
            
            state_dict = {}
            for key, value in ckpt.items():
                if 'triplane_head.gs_layer.out_layers' in key:
                    state_dict[key.replace('triplane_head.gs_layer.', '')] = value
                elif 'gs_layer.out_layers' in key:
                    state_dict[key.replace('gs_layer.', '')] = value
            
            if state_dict:
                missing_keys, unexpected_keys = self.gs_decoder_base.load_state_dict(state_dict, strict=False)
                loaded_count = len(state_dict) - len(missing_keys)
                print(f"Successfully loaded {loaded_count}/{len(state_dict)} GSLayer weights.")
                if missing_keys:
                    print(f"Missing keys ({len(missing_keys)}): {list(missing_keys)[:5]}{'...' if len(missing_keys) > 5 else ''}")
                if unexpected_keys:
                    print(f"Unexpected keys ({len(unexpected_keys)}): {list(unexpected_keys)[:5]}{'...' if len(unexpected_keys) > 5 else ''}")
                self.gs_decoder_base.freeze_scale()
                if hasattr(self, 'gs_decoder_refined'):
                    self.gs_decoder_refined.freeze_scale()
            else:
                print("Warning: No GSLayer weights found in checkpoint.")
        else:
            print("No GSLayer checkpoint path provided, using random initialization.")

    def _find_checkpoint_paths(self):

        checkpoint_path = SAM3D_CHECKPOINT_PATH
        mhr_path = SAM3D_MHR_PATH
        
        if checkpoint_path is None or not osp.exists(checkpoint_path):
            sam3d_repo_path = osp.join(
                osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))),
                'thirdparty', 'sam-3d-body'
            )
            ckpt_patterns = [
                osp.join(sam3d_repo_path, '**', '*.ckpt'),
                osp.join(sam3d_repo_path, '**', 'model.ckpt'),
                osp.join(sam3d_repo_path, 'checkpoints', '**', '*.ckpt'),
            ]
            for pattern in ckpt_patterns:
                matches = glob.glob(pattern, recursive=True)
                if matches:
                    checkpoint_path = matches[0]
                    ckpt_dir = osp.dirname(checkpoint_path)
                    for mhr_candidate in [
                        osp.join(ckpt_dir, 'assets', 'mhr_model.pt'),
                        osp.join(osp.dirname(ckpt_dir), 'assets', 'mhr_model.pt'),
                        osp.join(sam3d_repo_path, 'assets', 'mhr_model.pt'),
                    ]:
                        if osp.exists(mhr_candidate):
                            mhr_path = mhr_candidate
                            break
                    break
        
        return checkpoint_path, mhr_path

    def _load_from_huggingface(self):

        """Attempt to load model from Hugging Face as fallback."""
        try:
            from sam_3d_body.build_models import load_sam_3d_body_hf
            if SAM3DBodyEstimator is None:
                return
            
            print("Attempting to load SAM 3D Body model from Hugging Face...")
            hf_model, hf_cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3", device=sam_3d.device)
            sam_3d.model = hf_model
            sam_3d.model_cfg = hf_cfg
            sam_3d.estimator = SAM3DBodyEstimator(hf_model, hf_cfg, None, None, None)
            sam_3d.face = sam_3d.estimator.faces
            sam_3d.vertex_num = int(np.max(sam_3d.face)) + 1 if sam_3d.face is not None else None
            print("Successfully loaded model from Hugging Face!")
        except Exception as e:
            print(f"Failed to load from Hugging Face: {e}")

    def _init_mhr_head(self):

        """Initialize MHR head from loaded model or build from config."""
        if sam_3d.model is not None and hasattr(sam_3d.model, 'head_pose'):
            self.mhr_head = sam_3d.model.head_pose
        elif sam_3d.model_cfg is not None:
            # Build head from config
            head_type = "mhr"
            if (hasattr(sam_3d.model_cfg, 'MODEL') and 
                hasattr(sam_3d.model_cfg.MODEL, 'PERSON_HEAD') and
                hasattr(sam_3d.model_cfg.MODEL.PERSON_HEAD, 'POSE_TYPE')):
                head_type = sam_3d.model_cfg.MODEL.PERSON_HEAD.POSE_TYPE
            self.mhr_head = build_head(sam_3d.model_cfg, head_type=head_type)
        else:
            # Generate detailed error message
            self._raise_model_load_error()
        
        self.mhr_head.eval()
        for param in self.mhr_head.parameters():
            param.requires_grad = False

    def _raise_model_load_error(self):

        """Raise error when model loading fails."""
        raise RuntimeError("Failed to load SAM 3D Body model. Please ensure checkpoint and MHR model files are available.")

    def _extract_param(self, sam3d_param, key, default_shape, device):

        """Helper to extract and normalize parameter from sam3d_param."""
        val = sam3d_param.get(key, None)
        if val is None:
            return torch.zeros(default_shape, device=device)
        
        if isinstance(val, np.ndarray):
            val = torch.from_numpy(val).float()
        elif not isinstance(val, torch.Tensor):
            val = torch.tensor(val, dtype=torch.float32)
        
        val = val.to(device)
        if val.dim() == 1 and len(default_shape) == 2:
            val = val.unsqueeze(0)

        return val

    
    def _project_pose_to_pca(self, body_pose_params):
        """Project body_pose_params to 4D PCA space."""
        if not hasattr(self, '_pose_pca_mean') or self._pose_pca_mean is None:
            batch_size = body_pose_params.shape[0] if body_pose_params.dim() > 1 else 1
            return torch.zeros((batch_size, self.pose_pca_dim), 
                             device=body_pose_params.device, dtype=body_pose_params.dtype)
        
        if body_pose_params.dim() == 1:
            body_pose_params = body_pose_params.unsqueeze(0)
        
        pose_flat = body_pose_params.flatten(1)
        if pose_flat.shape[1] != self.body_pose_dim:
            pose_flat = pose_flat[:, :self.body_pose_dim] if pose_flat.shape[1] > self.body_pose_dim else torch.cat([pose_flat, torch.zeros((pose_flat.shape[0], self.body_pose_dim - pose_flat.shape[1]), device=pose_flat.device)], dim=1)
        
        pose_centered = pose_flat - self._pose_pca_mean.to(pose_flat.device)
        pose_pca = torch.matmul(pose_centered, self._pose_pca_components.to(pose_flat.device))
        return pose_pca

    def _register_or_update_buffer(self, name, tensor):
        """Register a buffer if it doesn't exist, otherwise update it."""
        if name in self._buffers:
            # Buffer is already registered
            buffer = self._buffers[name]
            if buffer is not None:
                # Update existing buffer
                buffer.data = tensor
            else:
                # Buffer is None, replace it directly
                self._buffers[name] = tensor
                # Update the attribute directly to bypass PyTorch's checks
                object.__setattr__(self, name, tensor)
        elif hasattr(self, name):
            # Attribute exists but not as a registered buffer
            attr = getattr(self, name)
            if attr is not None and hasattr(attr, 'data'):
                # Try to update if it has a data attribute
                attr.data = tensor
            else:
                # Remove attribute and register as buffer
                delattr(self, name)
                self.register_buffer(name, tensor)
        else:
            # Doesn't exist, register it
            self.register_buffer(name, tensor)

    def init(self, pose_pca_mean=None, pose_pca_components=None):

        if sam_3d.vertex_num is None:
            raise RuntimeError("SAM 3D vertex_num not initialized.")

        mesh_neutral_pose, _, _, _ = self.get_neutral_pose_human(use_id_info=True)
        device = mesh_neutral_pose.device if hasattr(mesh_neutral_pose, 'device') else torch.device('cuda')
        pos_enc_mesh = mesh_neutral_pose.to(device).reshape(-1, 3)
        actual_vertex_num = pos_enc_mesh.shape[0]

        if sam_3d.vertex_num != actual_vertex_num:
            print(f"Warning: sam_3d.vertex_num ({sam_3d.vertex_num}) != actual mesh vertices ({actual_vertex_num})")
            print(f"Updating vertex_num to match actual mesh: {actual_vertex_num}")
            sam_3d.vertex_num = actual_vertex_num
        
        vertex_num = sam_3d.vertex_num
        self._register_or_update_buffer('pos_enc_mesh', pos_enc_mesh.float().cuda())
        
        bbox_min = self._triplane_bbox_min.to(pos_enc_mesh.device)
        bbox_max = self._triplane_bbox_max.to(pos_enc_mesh.device)
        normalized = 2.0 * (pos_enc_mesh - bbox_min) / (bbox_max - bbox_min) - 1.0
        self._register_or_update_buffer('query_points_normalized', torch.clamp(normalized, -1.0, 1.0))
        
        with torch.no_grad():
            if sam_3d.face is not None and sam_3d.face.shape[0] > 0:
                neutral_mesh = Meshes(verts=pos_enc_mesh[None], faces=torch.LongTensor(sam_3d.face).to(device)[None])
                neutral_normal = neutral_mesh.verts_normals_packed().reshape(vertex_num, 3)
            else:
                neutral_normal = torch.zeros((vertex_num, 3), device=device)
        
        self._register_or_update_buffer('neutral_position', pos_enc_mesh.float().cuda())
        self._register_or_update_buffer('neutral_normal', neutral_normal.float().cuda())
        
        if pose_pca_mean is not None and pose_pca_components is not None:
            if isinstance(pose_pca_mean, np.ndarray):
                pose_pca_mean = torch.from_numpy(pose_pca_mean).float()
            if isinstance(pose_pca_components, np.ndarray):
                pose_pca_components = torch.from_numpy(pose_pca_components).float()
            self._register_or_update_buffer('_pose_pca_mean', pose_pca_mean.cuda())
            self._register_or_update_buffer('_pose_pca_components', pose_pca_components.cuda())
        else:
            print("Warning: No PCA components provided, using identity projection")
            if not hasattr(self, '_pose_pca_mean'):
                self.register_buffer('_pose_pca_mean', torch.zeros(self.body_pose_dim, dtype=torch.float32).cuda())
            if not hasattr(self, '_pose_pca_components'):
                self.register_buffer('_pose_pca_components', torch.eye(self.body_pose_dim, self.pose_pca_dim, dtype=torch.float32).cuda())
        
        self._register_or_update_buffer('skinning_weight', torch.cat([torch.ones((vertex_num, 1)), torch.zeros((vertex_num, sam_3d.joint_num-1))], dim=1).float().cuda())
        self._register_or_update_buffer('pose_dirs', torch.zeros((vertex_num*3, (sam_3d.joint_num-1)*9)).float().cuda())
        self._register_or_update_buffer('expr_dirs', torch.zeros((vertex_num, 3, 50)).float().cuda())
        self._register_or_update_buffer('is_rhand', torch.zeros((vertex_num,)).bool().cuda())
        self._register_or_update_buffer('is_lhand', torch.zeros((vertex_num,)).bool().cuda())
        self._register_or_update_buffer('is_face', torch.zeros((vertex_num,)).bool().cuda())
        self._register_or_update_buffer('is_face_expr', torch.zeros((vertex_num,)).bool().cuda())
        self._register_or_update_buffer('is_cavity', torch.zeros((vertex_num,)).bool().cuda())
        self._register_or_update_buffer('vertex_num', torch.LongTensor([vertex_num]).cuda())
    

    def get_optimizable_params(self):

        return [
            {'params': [self.triplane], 'name': 'triplane_human', 'lr': cfg.lr},
            {'params': list(self.gs_decoder_base.parameters()), 'name': 'gs_decoder_base_human', 'lr': cfg.lr},
            {'params': list(self.hash_grid.parameters()), 'name': 'hash_grid_human', 'lr': cfg.lr},
            {'params': list(self.gs_decoder_refined.parameters()), 'name': 'gs_decoder_refined_human', 'lr': cfg.lr},
            {'params': [self.shape_param], 'name': 'shape_param_human', 'lr': cfg.lr},
        ]

    def get_neutral_pose_human(self, use_id_info=False):
        
        vertex_num = int(sam_3d.vertex_num)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        mhr_head = self.mhr_head
        
        shape_params = self.shape_param.to(device)
        if shape_params.dim() == 1:
            shape_params = shape_params.unsqueeze(0) 
        scale_params = torch.zeros((1, mhr_head.num_scale_comps), device=device, dtype=torch.float32)
        
        with torch.no_grad():
            output = mhr_head.mhr_forward(
                global_trans=torch.zeros((1, 3), device=device, dtype=torch.float32),
                global_rot=torch.zeros((1, 3), device=device, dtype=torch.float32),
                body_pose_params=torch.zeros((1, 130), device=device, dtype=torch.float32),
                hand_pose_params=torch.zeros((1, 108), device=device, dtype=torch.float32),
                scale_params=scale_params,
                shape_params=shape_params,
                expr_params=torch.zeros((1, mhr_head.num_face_comps), device=device, dtype=torch.float32),
                return_keypoints=True,
                return_joint_coords=True,
                return_model_params=False,
                return_joint_rotations=False,
            )
        
        mesh_neutral_pose = output[0][0]  
        joint_neutral_pose = output[1][0] 
        joint_num = sam_3d.joint_num-1
        transform_mat_neutral_pose = torch.eye(4, device=device, dtype=torch.float32).repeat(joint_num, 1, 1)

        return mesh_neutral_pose, mesh_neutral_pose, joint_neutral_pose, transform_mat_neutral_pose

    def forward(self, sam3d_param, cam_param, is_world_coord=False):

        device = self.triplane.device      
        vertex_num = int(self.vertex_num)
        batch_size = 1
        
        global_trans = torch.zeros((batch_size, 3), device=device)  # MHR uses zeros for global_trans
        global_rot = self._extract_param(sam3d_param, 'global_rot', (batch_size, 3), device)
        body_pose_params = self._extract_param(sam3d_param, 'body_pose_params', (batch_size, 130), device)
        hand_pose_params = self._extract_param(sam3d_param, 'hand_pose_params', (batch_size, 108), device)
        shape_params = self.shape_param.to(device)
        if shape_params.dim() == 1:
            shape_params = shape_params.unsqueeze(0)  
            shape_params = shape_params[:1].expand(batch_size, -1)
           
        scale_params = self._extract_param(sam3d_param, 'scale_params', (batch_size, self.mhr_head.num_scale_comps), device)
        expr_params = self._extract_param(sam3d_param, 'expr_params', (batch_size, self.mhr_head.num_face_comps), device)
        
        mhr_output = self.mhr_head.mhr_forward(
            global_trans=global_trans,
            global_rot=global_rot,
            body_pose_params=body_pose_params,
            hand_pose_params=hand_pose_params,
            scale_params=scale_params,
            shape_params=shape_params,
            expr_params=expr_params,
            return_keypoints=True,
            return_joint_coords=True,
            return_joint_rotations=True,
        )
        
        mesh_posed = mhr_output[0][0]  
        joint_posed = mhr_output[1][0] 
        joint_rotations = mhr_output[4] if len(mhr_output) > 4 else None

        mesh_posed[..., [1, 2]] *= -1         
        mesh_posed = mesh_posed.to(device).reshape(-1, 3)
        
        tri_feat = self.extract_tri_feature()
        gs_base = self.gs_decoder_base(tri_feat) 
        mean_offset = gs_base['xyz'].reshape(-1, 3) 
        scale_base = gs_base['scale'].reshape(-1, 3)  
        rotation_base = gs_base['rotation'].reshape(-1, 4) 
        opacity_base = gs_base['opacity'].reshape(-1, 1) 
        sh_base = gs_base['sh'] 
        mean_3d = (mesh_posed + mean_offset).reshape(-1, 3)
        sh_base = sh_base.permute(0, 2, 1) 
        cam_pos = torch.matmul(torch.inverse(cam_param['R']), -cam_param['t'].view(3,1)).view(1,3)
        view_dir = F.normalize(mean_3d - cam_pos, p=2, dim=1)
        sh_degree = 0 
        rgb_base = torch.clamp_min(eval_sh(sh_degree, sh_base, view_dir) + 0.5, 0.0)
        rgb_base = rgb_base.reshape(-1, 3)
        
        pose_pca_4d = self._project_pose_to_pca(body_pose_params.squeeze(0))
        pose_encoding = pose_pca_4d.expand(vertex_num, -1)
        
        position = self.neutral_position.to(device)
        normal = self.neutral_normal.to(device)
        
        # Pass pose, position, and normal through hash grid encoding
        feat_refined = self.hash_grid(pose_encoding, position, normal)
        gs_refined = self.gs_decoder_refined(feat_refined)
        mean_offset_offset = gs_refined['xyz'].reshape(-1, 3)
        scale_refined_raw = gs_refined['scale'].reshape(-1, 3)
        sh_refined = gs_refined['sh'] 
        mean_3d_refined = (mean_3d + mean_offset_offset).reshape(-1, 3)
        # Use base scale only for refined output
        scale_refined = scale_base 
        scale_offset = scale_refined - scale_base 

        if sh_refined.dim() == 3:
            sh_refined = sh_refined.squeeze(1) if sh_refined.shape[1] == 1 else sh_refined
        if sh_refined.dim() == 2 and sh_refined.shape[-1] == 3:
            sh_refined = sh_refined.unsqueeze(1)

        if sh_refined.shape[0] != vertex_num:
            if sh_refined.shape[0] > vertex_num:
                sh_refined = sh_refined[:vertex_num]
            else:
                padding = torch.zeros((vertex_num - sh_refined.shape[0], sh_refined.shape[1], 3), device=device, dtype=sh_refined.dtype)
                sh_refined = torch.cat([sh_refined, padding], dim=0)

        sh_refined = sh_refined.permute(0, 2, 1)  # [vertex_num, 3, sh_coeffs]
        view_dir_refined = F.normalize(mean_3d_refined - cam_pos, p=2, dim=1)
        # Compute RGB offset from refined network (additive to base)
        rgb_refined_offset = torch.clamp_min(eval_sh(sh_degree, sh_refined, view_dir_refined) + 0.5, 0.0)
        rgb_refined_offset = rgb_refined_offset.reshape(-1, 3)
        # Add refined RGB offset to base RGB (additive combination)
        rgb_refined = rgb_base + rgb_refined_offset
        rgb_refined = rgb_refined.reshape(-1, 3)
        trans_key = 'pred_cam_t' if 'pred_cam_t' in sam3d_param else 'trans'
        trans = self._extract_param(sam3d_param, trans_key, (1, 3), device)
        if trans.dim() == 2 and trans.shape[0] > 0:
            trans = trans[0]
        if trans.device != mean_3d.device:
            trans = trans.to(mean_3d.device)
        mean_3d = mean_3d + trans
        mean_3d_refined = mean_3d_refined + trans
        
        if not is_world_coord:
            R = cam_param['R'].to(device)
            t = cam_param['t'].to(device)
            R = R[0] if R.dim() == 3 else R.reshape(-1, 3, 3)[0] if R.dim() == 3 else R
            t = t.reshape(-1, 3)[0] if t.dim() > 2 else t.view(1, 3) if t.dim() == 1 else t[:1] if t.dim() == 2 and t.shape[0] > 1 else t
            mean_3d = mean_3d.reshape(-1, 3)
            mean_3d_refined = mean_3d_refined.reshape(-1, 3)
            R_inv = torch.inverse(R[0] if R.dim() == 3 else R)
            mean_3d = torch.matmul(R_inv, (mean_3d - t).permute(1, 0)).reshape(3, -1).permute(1, 0)
            mean_3d_refined = torch.matmul(R_inv, (mean_3d_refined - t).permute(1, 0)).reshape(3, -1).permute(1, 0)
        
        mean_offset = mean_offset.reshape(vertex_num, 3)
        mean_offset_offset = mean_offset_offset.reshape(vertex_num, 3)
        scale_base = scale_base.reshape(vertex_num, 3)
        scale_refined = scale_refined.reshape(vertex_num, 3)
        scale_offset = scale_offset.reshape(vertex_num, 3)
        rotation_base = rotation_base.reshape(vertex_num, 4)
        opacity_base = opacity_base.reshape(vertex_num, 1)
        rgb_base = rgb_base.reshape(vertex_num, 3)
        rgb_refined = rgb_refined.reshape(vertex_num, 3)
        mean_3d = mean_3d.reshape(vertex_num, 3)
        mean_3d_refined = mean_3d_refined.reshape(vertex_num, 3)
    
        scale_base = torch.clamp(torch.where(torch.isnan(scale_base) | torch.isinf(scale_base) | (scale_base <= 0), 
                                             torch.ones_like(scale_base) * 0.001, scale_base), min=0.001)
        scale_refined = torch.clamp(torch.where(torch.isnan(scale_refined) | torch.isinf(scale_refined) | (scale_refined <= 0), 
                                                torch.ones_like(scale_refined) * 0.001, scale_refined), min=0.001)
        
        rotation_base = torch.nn.functional.normalize(
            torch.where(torch.isnan(rotation_base) | torch.isinf(rotation_base),
                       torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=rotation_base.dtype).expand_as(rotation_base),
                       rotation_base), p=2, dim=-1, eps=1e-8)
        
        # Fix opacity (must be in [0, 1])
        opacity_base = torch.clamp(torch.where(torch.isnan(opacity_base) | torch.isinf(opacity_base),
                                              torch.ones_like(opacity_base) * 0.99, opacity_base), min=0.0, max=1.0)
        
        # Fix RGB (must be in [0, 1])
        rgb_base = torch.clamp(torch.where(torch.isnan(rgb_base) | torch.isinf(rgb_base),
                                          torch.zeros_like(rgb_base), rgb_base), min=0.0, max=1.0)
        # Clamp refined RGB after additive combination (base + offset)
        rgb_refined = torch.clamp(torch.where(torch.isnan(rgb_refined) | torch.isinf(rgb_refined),
                                             torch.zeros_like(rgb_refined), rgb_refined), min=0.0, max=1.0)
        
        mean_3d = torch.where(torch.isnan(mean_3d) | torch.isinf(mean_3d), torch.zeros_like(mean_3d), mean_3d)
        mean_3d_refined = torch.where(torch.isnan(mean_3d_refined) | torch.isinf(mean_3d_refined), torch.zeros_like(mean_3d_refined), mean_3d_refined)
        
        return (
            {'mean_3d': mean_3d, 'opacity': opacity_base, 'scale': scale_base, 'rotation': rotation_base, 'rgb': rgb_base},
            {'mean_3d': mean_3d_refined, 'opacity': opacity_base, 'scale': scale_refined, 'rotation': rotation_base, 'rgb': rgb_refined},
            {'mean_offset': mean_offset, 'mean_offset_offset': mean_offset_offset, 'scale_offset': scale_offset, 'rgb_offset': rgb_refined_offset},
            mesh_posed
        )

    def extract_tri_feature(self):
        """Extract triplane features at query points (mesh vertices).
        Uses bbox-based normalization matching F4DHuman-Priv's triplane_sampler.py
        Uses cached normalized coordinates for better performance.
        """
        device = self.triplane.device
        
        # Use cached normalized coordinates (computed once in init())
        xyz = self.query_points_normalized.to(device)
        
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        xy = torch.stack([x, y], dim=1)
        xz = torch.stack([x, z], dim=1)
        yz = torch.stack([y, z], dim=1)
        
        # Expand for batch dimension and grid_sample
        xy = xy[None, :, None, :]  # [1, N, 1, 2]
        xz = xz[None, :, None, :]  # [1, N, 1, 2]
        yz = yz[None, :, None, :]  # [1, N, 1, 2]
        
        # Sample from triplane (matching F4DHuman-Priv's align_corners=True)
        feat_xy = F.grid_sample(
            self.triplane[0, None, :, :, :], xy,
            mode='bilinear', padding_mode='border', align_corners=True
        )[:, :, :, 0].permute(0, 2, 1)  # [1, N, C]
        
        feat_xz = F.grid_sample(
            self.triplane[1, None, :, :, :], xz,
            mode='bilinear', padding_mode='border', align_corners=True
        )[:, :, :, 0].permute(0, 2, 1)  # [1, N, C]
        
        feat_yz = F.grid_sample(
            self.triplane[2, None, :, :, :], yz,
            mode='bilinear', padding_mode='border', align_corners=True
        )[:, :, :, 0].permute(0, 2, 1)  # [1, N, C]
        
        tri_feat = torch.cat([feat_xy, feat_xz, feat_yz], dim=2)
        return tri_feat.squeeze(0) 

    def forward_geo_network(self, tri_feat, sam3d_param):

        device = self.triplane.device
        tri_feat = tri_feat.to(device)
        pose_encoding = torch.zeros((tri_feat.shape[0], self.body_pose_dim), device=device)
        geo_offset_feat = self.geo_offset_net(torch.cat((tri_feat, pose_encoding.detach()), 1))
        return self.mean_offset_offset_net(geo_offset_feat), self.scale_offset_net(geo_offset_feat)

    def forward_rgb_network(self, tri_feat, sam3d_param, cam_param, xyz):

        device = self.triplane.device
        tri_feat, xyz = tri_feat.to(device), xyz.to(device)
        pose_encoding = torch.zeros((tri_feat.shape[0], self.body_pose_dim), device=device)
        
        with torch.no_grad():
            if sam_3d.face is not None and sam_3d.face.shape[0] > 0:
                normal = Meshes(verts=xyz[None], faces=torch.LongTensor(sam_3d.face).to(device)[None]).verts_normals_packed().reshape(xyz.shape[0], 3)
                if hasattr(self, 'is_cavity') and self.is_cavity is not None:
                    normal = normal * (1 - self.is_cavity[:,None].float().to(device)) - normal * self.is_cavity[:,None].float().to(device)
            else:
                normal = torch.zeros((xyz.shape[0], 3), device=device)
        
        feat = torch.cat((tri_feat, pose_encoding.detach(), normal.detach()), 1)
        rgb_offset = self.rgb_offset_net(feat)
        return rgb_offset

    def get_transform_mat_vertex(self, transform_mat_joint, nn_vertex_idxs):

        device = self.skinning_weight.device
        skinning_weight = self.skinning_weight[nn_vertex_idxs.to(device),:]
        return torch.matmul(skinning_weight, transform_mat_joint.to(device).view(sam_3d.joint_num,16)).view(int(self.vertex_num),4,4)

    def lbs(self, xyz, transform_mat_vertex, trans):

        xyz = torch.cat((xyz.to(transform_mat_vertex.device), torch.ones_like(xyz[:,:1])),1)
        return torch.bmm(transform_mat_vertex, xyz[:,:,None]).view(int(self.vertex_num),4)[:,:3] + trans.to(transform_mat_vertex.device)


class GaussianRenderer(nn.Module):

    def __init__(self):

        super().__init__()
    
    def forward(self, gaussian_assets, img_shape, cam_param, bg=torch.ones((3)).float().cuda()):

        mean_3d = gaussian_assets['mean_3d']
        
        # Check for NaN/Inf in inputs and fix them
        # Check mean_3d
        if torch.isnan(mean_3d).any() or torch.isinf(mean_3d).any():
            print(f"WARNING: NaN/Inf in mean_3d: NaN={torch.isnan(mean_3d).sum()}, Inf={torch.isinf(mean_3d).sum()}")
            mean_3d = torch.where(torch.isnan(mean_3d) | torch.isinf(mean_3d), torch.zeros_like(mean_3d), mean_3d)
        
        # Check scale
        # Match F4DHuman: use 1e-5 as minimum (not 0.01) to allow smaller Gaussians
        scale = gaussian_assets['scale']
        if torch.isnan(scale).any() or torch.isinf(scale).any() or (scale <= 0).any():
            print(f"WARNING: Invalid scale: NaN={torch.isnan(scale).sum()}, Inf={torch.isinf(scale).sum()}, <=0={(scale <= 0).sum()}")
            # Use 1e-5 as default for NaN/Inf recovery (matching F4DHuman's clip_scaling min)
            scale = torch.clamp(torch.where(torch.isnan(scale) | torch.isinf(scale) | (scale <= 0), torch.ones_like(scale) * 1e-5, scale), min=1e-5)
        
        # Check rotation (quaternion should be normalized)
        rotation = gaussian_assets['rotation']
        if torch.isnan(rotation).any() or torch.isinf(rotation).any():
            print(f"WARNING: NaN/Inf in rotation: NaN={torch.isnan(rotation).sum()}, Inf={torch.isinf(rotation).sum()}")
            rotation = torch.where(torch.isnan(rotation) | torch.isinf(rotation), torch.tensor([1.0, 0.0, 0.0, 0.0], device=rotation.device, dtype=rotation.dtype).expand_as(rotation), rotation)
        # Normalize quaternions to prevent invalid rotations
        rotation = torch.nn.functional.normalize(rotation, p=2, dim=-1, eps=1e-8)
        
        # Check opacity
        opacity = gaussian_assets['opacity']
        if torch.isnan(opacity).any() or torch.isinf(opacity).any():
            print(f"WARNING: NaN/Inf in opacity: NaN={torch.isnan(opacity).sum()}, Inf={torch.isinf(opacity).sum()}")
            opacity = torch.clamp(torch.where(torch.isnan(opacity) | torch.isinf(opacity), torch.ones_like(opacity) * 0.99, opacity), min=0.0, max=1.0)
        
        # Check RGB
        rgb = gaussian_assets['rgb']
        if torch.isnan(rgb).any() or torch.isinf(rgb).any():
            print(f"WARNING: NaN/Inf in rgb: NaN={torch.isnan(rgb).sum()}, Inf={torch.isinf(rgb).sum()}")
            rgb = torch.clamp(torch.where(torch.isnan(rgb) | torch.isinf(rgb), torch.zeros_like(rgb), rgb), min=0.0, max=1.0)
        
        fov = get_fov(cam_param['focal'], cam_param['princpt'], img_shape)
        view_matrix = get_view_matrix(cam_param['R'], cam_param['t']).permute(1,0)
        proj_matrix = get_proj_matrix(cam_param['focal'], cam_param['princpt'], img_shape, 0.01, 100, 1.0).permute(1,0)
        raster_settings = GaussianRasterizationSettings(
            image_height=img_shape[0], image_width=img_shape[1],
            tanfovx=float(torch.tan(fov[0]/2)), tanfovy=float(torch.tan(fov[1]/2)),
            bg=bg, scale_modifier=1.0, viewmatrix=view_matrix, projmatrix=torch.mm(view_matrix, proj_matrix),
            sh_degree=0, campos=view_matrix.inverse()[3,:3], prefiltered=False, debug=False
        )
        point_num = mean_3d.shape[0]
        mean_2d = torch.zeros((point_num,3)).float().cuda()
        mean_2d.requires_grad = True
        mean_2d.retain_grad()
        render_img, radius, render_depthmap, render_mask = GaussianRasterizer(raster_settings=raster_settings)(
            means3D=mean_3d, means2D=mean_2d, shs=None, colors_precomp=rgb,
            opacities=opacity, scales=scale,
            rotations=rotation, cov3D_precomp=None)
        return {'img': render_img, 'depthmap': render_depthmap, 'mask': render_mask, 'mean_2d': mean_2d, 'is_vis': radius > 0, 'radius': radius}


class SAM3DParamDict(nn.Module):

    def __init__(self):

        super().__init__()

    def init(self, sam3d_outputs):

        _sam3d_params = {}
        for frame_idx in sam3d_outputs.keys():
            _sam3d_params[str(frame_idx)] = nn.ParameterDict({})
            output = sam3d_outputs[frame_idx]
            for key in ['pred_vertices', 'pred_keypoints_3d', 'pred_joint_coords', 'pred_pose_raw', 'pred_cam_t', 'global_rot', 'body_pose_params', 'hand_pose_params', 'shape_params']:
                if key in output:
                    val = output[key]
                    if isinstance(val, np.ndarray):
                        val = torch.from_numpy(val).float().cuda()
                    # Map keys: pred_cam_t -> trans (for consistency with HumanGaussianSAM.forward)
                    # pred_joint_coords/pred_keypoints_3d -> joints, pred_* -> remove pred_ prefix
                    mapped_key = key.replace('pred_', '').replace('pred_joint_coords', 'joints').replace('pred_keypoints_3d', 'joints')
                    if mapped_key == 'cam_t':
                        mapped_key = 'trans'  # Use 'trans' instead of 'cam_t' for consistency
                    _sam3d_params[str(frame_idx)][mapped_key] = nn.Parameter(val)
        self.sam3d_params = nn.ParameterDict(_sam3d_params)

    def get_optimizable_params(self):

        return [{'params': [self.sam3d_params[frame_idx][param_name]], 'name': f'sam3d_{param_name}_{frame_idx}', 'lr': cfg.smplx_param_lr if hasattr(cfg, 'smplx_param_lr') else cfg.lr} for frame_idx in self.sam3d_params.keys() for param_name in self.sam3d_params[frame_idx].keys()]

    def forward(self, frame_idxs):
        
        return [{param_name: self.sam3d_params[str(int(frame_idx))][param_name] for param_name in self.sam3d_params[str(int(frame_idx))].keys()} for frame_idx in frame_idxs]
