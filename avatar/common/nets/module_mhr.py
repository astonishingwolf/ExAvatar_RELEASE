import os
import os.path as osp
import sys
import glob
common_dir = osp.dirname(osp.dirname(osp.abspath(__file__)))
if common_dir not in sys.path:
    sys.path.insert(0, common_dir)
main_dir = osp.join(osp.dirname(common_dir), 'main')
if main_dir not in sys.path:
    sys.path.insert(0, main_dir)

import torch
import torch.nn as nn
from torch.nn import functional as F
import math
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix, matrix_to_quaternion
from pytorch3d.ops import knn_points
from utils.transforms import eval_sh, RGB2SH, SH2RGB, get_fov, get_view_matrix, get_proj_matrix
from utils.sam import sam_3d, SAM3D_CHECKPOINT_PATH, SAM3D_MHR_PATH
try:
    from sam_3d_body import SAM3DBodyEstimator
except ImportError:
    SAM3DBodyEstimator = None

from typing import Optional, Tuple

from diff_gaussian_rasterization_depth import GaussianRasterizationSettings, GaussianRasterizer
from nets.layer import make_linear_layers
from pytorch3d.structures import Meshes
from config import cfg
import numpy as np
try:
    from .mhr_animatable_gaussians_local import MHRAnimatableGaussians
except ImportError:
    from nets.mhr_animatable_gaussians_local import MHRAnimatableGaussians
os.environ['TORCH_USE_CUDA_DSA'] = '1'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
# Import GSLayer from local implementation
from .gs_layer import GSLayer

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




class TriplaneSampler(nn.Module):
    """
    Lightweight triplane sampler without GSLayer.
    """

    def __init__(
        self,
        triplane_channels: int = 256,
        triplane_bbox_min: Tuple[float, float, float] = (-0.7185, -0.0869, -0.1587),
        triplane_bbox_max: Tuple[float, float, float] = (0.7185, 1.8126, 0.2759),
    ):
        super().__init__()
        self.triplane_channels = triplane_channels

        self.register_buffer("query_points_normalized", None)
        self.register_buffer("_query_points", None)
        self.register_buffer("_bbox_min", torch.tensor(triplane_bbox_min, dtype=torch.float32))
        self.register_buffer("_bbox_max", torch.tensor(triplane_bbox_max, dtype=torch.float32))

    @property
    def query_points(self) -> Optional[torch.Tensor]:
        return self._query_points

    def set_query_points(self, query_points: torch.Tensor):
        self._query_points = query_points.detach()
        bbox_min = self._bbox_min.to(query_points.device)
        bbox_max = self._bbox_max.to(query_points.device)
        normalized = 2.0 * (query_points - bbox_min) / (bbox_max - bbox_min) - 1.0
        self.query_points_normalized = torch.clamp(normalized, -1.0, 1.0)

    def sample_triplane(self, triplane: torch.Tensor) -> torch.Tensor:
        if self.query_points_normalized is None:
            raise RuntimeError("Call set_query_points() before sampling triplane")

        is_unbatched = triplane.dim() == 4
        if is_unbatched:
            triplane = triplane.unsqueeze(0)

        xyz = self.query_points_normalized
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]

        xy = torch.stack([x, y], dim=1)
        xz = torch.stack([x, z], dim=1)
        yz = torch.stack([y, z], dim=1)

        B = triplane.shape[0]
        xy = xy[None, :, None, :].expand(B, -1, -1, -1)
        xz = xz[None, :, None, :].expand(B, -1, -1, -1)
        yz = yz[None, :, None, :].expand(B, -1, -1, -1)

        feat_xy = F.grid_sample(
            triplane[:, 0], xy,
            mode="bilinear", padding_mode="border", align_corners=True
        )
        feat_xz = F.grid_sample(
            triplane[:, 1], xz,
            mode="bilinear", padding_mode="border", align_corners=True
        )
        feat_yz = F.grid_sample(
            triplane[:, 2], yz,
            mode="bilinear", padding_mode="border", align_corners=True
        )

        feat_xy = feat_xy[:, :, :, 0].permute(0, 2, 1)
        feat_xz = feat_xz[:, :, :, 0].permute(0, 2, 1)
        feat_yz = feat_yz[:, :, :, 0].permute(0, 2, 1)

        tri_feat = torch.cat([feat_xy, feat_xz, feat_yz], dim=2)
        if is_unbatched:
            tri_feat = tri_feat.squeeze(0)
        return tri_feat

    def forward(self, triplane: torch.Tensor) -> torch.Tensor:
        return self.sample_triplane(triplane)

    def get_output_dim(self) -> int:
        return self.triplane_channels * 3



class HumanGaussianMHR(nn.Module):

    def __init__(self, avg_shape_param=None):
        super().__init__()
        
        # Try to load model if not already loaded
        if sam_3d.model is None or sam_3d.model_cfg is None:
            checkpoint_path, mhr_path = self._find_checkpoint_paths()
            sam_3d.load_model_MHR(checkpoint_path=checkpoint_path, mhr_path=mhr_path)
            
            # Fallback to Hugging Face if local files not found
            if sam_3d.model is None or sam_3d.model_cfg is None:
                self._load_from_huggingface()

        # Initialize MHRAnimatableGaussians from F4DHuman
        mhr_model_path = SAM3D_MHR_PATH
        if mhr_model_path is None or not osp.exists(mhr_model_path):
            _, mhr_path = self._find_checkpoint_paths()
            mhr_model_path = mhr_path
        self.mhr_ag = MHRAnimatableGaussians(
            device=torch.device('cuda'),
            lod=1,
            mhr_model_path=mhr_model_path,
        )
        if sam_3d.face is None and hasattr(self.mhr_ag, 'faces'):
            sam_3d.face = self.mhr_ag.faces.detach().cpu().numpy()
        if sam_3d.vertex_num is None:
            sam_3d.vertex_num = int(self.mhr_ag.num_verts)

        # the sampler used in SAM 3DGS
        self.triplane_sampler = TriplaneSampler()

        self.triplane = nn.Parameter(torch.zeros((3,*cfg.triplane_shape)).float().cuda())
        self.body_pose_dim = (len(sam_3d.joint_part.get('body', range(20))) - 1) * 6
        tri_feat_dim = cfg.triplane_shape[0] * 3
        
        triplane_bbox_min = (-0.7185, -0.0869, -0.1587)
        triplane_bbox_max = (0.7185, 1.8126, 0.2759)
        self.register_buffer('_triplane_bbox_min', torch.tensor(triplane_bbox_min, dtype=torch.float32))
        self.register_buffer('_triplane_bbox_max', torch.tensor(triplane_bbox_max, dtype=torch.float32))

        self.fix_setup = False
        if self.fix_setup:
            fix_rotation = isotropic_gaussians = True
        else:
            fix_rotation = isotropic_gaussians = False

        self.gs_decoder_base = GSLayer(
            in_channels=tri_feat_dim,  # 768 = 256 * 3
            use_rgb=True,
            n_layers=2,  # Changed from 3 to 2 to match F4DHuman (layers: 0=input->hidden, 2=hidden->output)
            hidden_channels=128,
            clip_scaling=0.2, #0.8,  # Allow scales up to 0.8
            init_scaling=-5.0,
            init_density=0.99,
            sh_degree=0,
            xyz_offset=True,
            restrict_offset=True,
            xyz_offset_max_step=0.1,
            fix_opacity=True,
            fix_rotation=fix_rotation,
            isotropic_gaussians=isotropic_gaussians,
            use_fine_feat=False,
            do_initialize=True,
        )
        
        # GSLayer for refined prediction (pose-dependent, includes pose encoding and normal)
        refined_feat_dim = tri_feat_dim + self.body_pose_dim + 3  # triplane + pose + normal
        self.gs_decoder_refined = GSLayer(
            in_channels=refined_feat_dim,
            use_rgb=True,
            n_layers=2,  # Changed from 3 to 2 to match F4DHuman architecture
            hidden_channels=128,
            clip_scaling=None,  # No max clamping to match old behavior
            init_scaling=-5.0,
            init_density=0.99,
            sh_degree=0,
            xyz_offset=True,
            restrict_offset=True,
            xyz_offset_max_step=0.1,
            fix_opacity=False,
            fix_rotation=False,
            isotropic_gaussians=False,
            use_fine_feat=False,
            do_initialize=True,
        )
        # breakpoint()
        num_shape_comps = self.mhr_ag.num_identity_blendshapes if self.mhr_ag.num_identity_blendshapes else 45
        if avg_shape_param is not None:
            if isinstance(avg_shape_param, torch.Tensor):
                init_shape = avg_shape_param.cuda()
            else:
                init_shape = torch.FloatTensor(avg_shape_param).cuda()
            if init_shape.dim() > 1:
                init_shape = init_shape.flatten()
            if init_shape.numel() > num_shape_comps:
                init_shape = init_shape[:num_shape_comps]
            elif init_shape.numel() < num_shape_comps:
                init_shape = F.pad(init_shape, (0, num_shape_comps - init_shape.numel()))
            self.shape_param = nn.Parameter(init_shape.float())
        else:
            self.shape_param = nn.Parameter(torch.zeros(num_shape_comps).float().cuda())

        self.joint_offset = nn.Parameter(torch.zeros((sam_3d.joint_num, 3)).float().cuda())
        self.joint_offset.requires_grad = False  # Not optimizable, only used for loss computation

    def load_pretrained_checkpoints(self, triplane_path, gslayer_checkpoint_path):
        """Load pretrained triplane and GSLayer weights from checkpoints.
        
        Args:
            triplane_path (str): Path to triplane checkpoint file (.pth) - expects shape [3, 256, 128, 128] or [1, 3, 256, 128, 128]
            gslayer_checkpoint_path (str): Path to GSLayer checkpoint file (.pth) - expects keys 'triplane_head.gs_layer.*'
        """
        device = next(self.parameters()).device
        expected_triplane_shape = (3, cfg.triplane_shape[0], cfg.triplane_shape[1], cfg.triplane_shape[2])  # [3, 256, 128, 128]
        
        # Load triplane checkpoint
        if triplane_path is not None and triplane_path:
            if not osp.exists(triplane_path):
                print(f"Warning: Triplane checkpoint not found at {triplane_path}. Using random initialization.")
            else:
                print(f"Loading triplane from {triplane_path}")
                triplane_ckpt = torch.load(triplane_path, map_location=device, weights_only=False)
                
                # Extract triplane tensor
                if isinstance(triplane_ckpt, dict):
                    triplane_data = triplane_ckpt.get('triplane', None)
                    if triplane_data is None:
                        # Try to find any triplane key
                        triplane_keys = [k for k in triplane_ckpt.keys() if 'triplane' in k and not isinstance(triplane_ckpt[k], dict)]
                        if triplane_keys:
                            triplane_data = triplane_ckpt[triplane_keys[0]]
                else:
                    triplane_data = triplane_ckpt
                
                if triplane_data is None:
                    print("Warning: Could not find triplane data in checkpoint.")
                else:
                    # Remove batch dimension if present: [1, 3, 256, 128, 128] -> [3, 256, 128, 128]
                    if triplane_data.dim() == 5 and triplane_data.shape[0] == 1:
                        triplane_data = triplane_data.squeeze(0)
                    
                    # Verify shape matches expected
                    if triplane_data.shape != expected_triplane_shape:
                        raise ValueError(
                            f"Triplane shape mismatch: got {triplane_data.shape}, expected {expected_triplane_shape}. "
                            f"Please ensure checkpoint triplane has shape {expected_triplane_shape}"
                        )
                    
                    # Load into model
                    with torch.no_grad():
                        self.triplane.data = triplane_data.float()
                    print(f"Successfully loaded triplane with shape {self.triplane.shape}")
        else:
            print("No triplane checkpoint path provided, using random initialization.")
        
        # Load GSLayer checkpoint
        if gslayer_checkpoint_path is not None and gslayer_checkpoint_path:
            if not osp.exists(gslayer_checkpoint_path):
                print(f"Warning: GSLayer checkpoint not found at {gslayer_checkpoint_path}. Using random initialization.")
                return
            print(f"Loading GSLayer weights from {gslayer_checkpoint_path}")
            gslayer_ckpt = torch.load(gslayer_checkpoint_path, map_location=device, weights_only=False)
            
            if not isinstance(gslayer_ckpt, dict):
                print("Warning: GSLayer checkpoint is not a dictionary, skipping.")
                return

            gslayer_state_dict = {}
            for key, value in gslayer_ckpt.items():
                # Handle two possible key formats:
                # 1. 'triplane_head.gs_layer.out_layers.*' -> 'out_layers.*'
                # 2. 'gs_layer.out_layers.*' -> 'out_layers.*'
                if 'triplane_head.gs_layer.out_layers' in key:
                    # Remove 'triplane_head.gs_layer.' prefix to get relative key
                    new_key = key.replace('triplane_head.gs_layer.', '')
                    gslayer_state_dict[new_key] = value
                elif 'gs_layer.out_layers' in key:
                    # Remove 'gs_layer.' prefix to get relative key
                    new_key = key.replace('gs_layer.', '')
                    gslayer_state_dict[new_key] = value

            if gslayer_state_dict:
                model_keys = set(self.gs_decoder_base.state_dict().keys())
                ckpt_keys = set(gslayer_state_dict.keys())
                
                print(f"Model has {len(model_keys)} keys, checkpoint has {len(ckpt_keys)} keys")
                print(f"Matching keys: {len(model_keys & ckpt_keys)}")
                
                missing_keys, unexpected_keys = self.gs_decoder_base.load_state_dict(gslayer_state_dict, strict=False)
                
                loaded_count = len(gslayer_state_dict) - len(missing_keys)
                print(f"Successfully loaded {loaded_count}/{len(gslayer_state_dict)} GSLayer weights into gs_decoder_base.")
                
                if missing_keys:
                    print(f"Missing keys ({len(missing_keys)}): {list(missing_keys)[:5]}{'...' if len(missing_keys) > 5 else ''}")
                    # Show sample model keys for comparison
                    print(f"Sample model keys: {list(model_keys)[:3]}")
                if unexpected_keys:
                    print(f"Unexpected keys ({len(unexpected_keys)}): {list(unexpected_keys)[:5]}{'...' if len(unexpected_keys) > 5 else ''}")
                
                # Freeze scale parameters after loading checkpoint
                self.gs_decoder_base.freeze_scale()
                if hasattr(self, 'gs_decoder_refined'):
                    self.gs_decoder_refined.freeze_scale()
            else:
                print("Warning: No GSLayer weights found in checkpoint (expected keys with 'triplane_head.gs_layer.out_layers' or 'gs_layer.out_layers').")
        else:
            print("No GSLayer checkpoint path provided, using random initialization.")

    def _find_checkpoint_paths(self):

        """Search for checkpoint and MHR model files in various locations."""
        checkpoint_path = SAM3D_CHECKPOINT_PATH
        mhr_path = SAM3D_MHR_PATH
        
        # If checkpoint not found, search recursively in sam-3d-body directory
        if checkpoint_path is None or not osp.exists(checkpoint_path):
            sam3d_repo_path = osp.join(
                osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))),
                'thirdparty', 'sam-3d-body'
            )
            
            # Search patterns for checkpoint files
            ckpt_patterns = [
                osp.join(sam3d_repo_path, '**', '*.ckpt'),
                osp.join(sam3d_repo_path, '**', 'model.ckpt'),
                osp.join(sam3d_repo_path, 'checkpoints', '**', '*.ckpt'),
            ]
            
            for pattern in ckpt_patterns:
                matches = glob.glob(pattern, recursive=True)
                if matches:
                    checkpoint_path = matches[0]
                    # Find corresponding MHR file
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

    def init(self):

        # Get actual mesh vertices for triplane feature extraction
        # This is critical - pos_enc_mesh must contain real vertex positions, not zeros!
        pos_enc_mesh = self.mhr_ag.query_points.to(self.triplane.device).reshape(-1, 3)
        
        # CRITICAL: Ensure vertex_num matches actual mesh vertices
        # F4DHuman uses 18439 vertices (MHR mesh), not 10475 (SMPL-X)
        actual_vertex_num = pos_enc_mesh.shape[0]
        if sam_3d.vertex_num != actual_vertex_num:
            print(f"Warning: sam_3d.vertex_num ({sam_3d.vertex_num}) != actual mesh vertices ({actual_vertex_num})")
            print(f"Updating vertex_num to match actual mesh: {actual_vertex_num}")
            sam_3d.vertex_num = actual_vertex_num
        
        vertex_num = sam_3d.vertex_num

        self.register_buffer('pos_enc_mesh', pos_enc_mesh.float().cuda())
        
        # Optionally update bbox from actual mesh (can be disabled to use default F4DHuman-Priv values)
        # Uncomment the following lines to compute bbox from mesh:
        # mesh_bbox_min = pos_enc_mesh.min(dim=0)[0]
        # mesh_bbox_max = pos_enc_mesh.max(dim=0)[0]
        # self._triplane_bbox_min.data = mesh_bbox_min
        # self._triplane_bbox_max.data = mesh_bbox_max
        self.register_buffer('skinning_weight', torch.cat([torch.ones((vertex_num, 1)), torch.zeros((vertex_num, sam_3d.joint_num-1))], dim=1).float().cuda())
        self.register_buffer('pose_dirs', torch.zeros((vertex_num*3, (sam_3d.joint_num-1)*9)).float().cuda())
        self.register_buffer('expr_dirs', torch.zeros((vertex_num, 3, 50)).float().cuda())
        self.register_buffer('is_rhand', torch.zeros((vertex_num,)).bool().cuda())
        self.register_buffer('is_lhand', torch.zeros((vertex_num,)).bool().cuda())
        self.register_buffer('is_face', torch.zeros((vertex_num,)).bool().cuda())
        self.register_buffer('is_face_expr', torch.zeros((vertex_num,)).bool().cuda())
        self.register_buffer('is_cavity', torch.zeros((vertex_num,)).bool().cuda())
        self.register_buffer('vertex_num', torch.LongTensor([vertex_num]).cuda())

    def get_optimizable_params(self):

        return [
            {'params': [self.triplane], 'name': 'triplane_human', 'lr': cfg.lr},
            {'params': list(self.gs_decoder_base.parameters()), 'name': 'gs_decoder_base_human', 'lr': cfg.lr},
            {'params': list(self.gs_decoder_refined.parameters()), 'name': 'gs_decoder_refined_human', 'lr': cfg.lr},
            {'params': [self.shape_param], 'name': 'shape_param_human', 'lr': cfg.lr},
        ]

    def get_neutral_pose_human(self, use_id_info=False):
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        shape_params = self.shape_param.to(device)
        if shape_params.dim() == 1:
            shape_params = shape_params.unsqueeze(0)

        with torch.no_grad():
            mesh_neutral_pose = self.mhr_ag._compute_rest_pose(shape_params)[0]

        joint_num = sam_3d.joint_num - 1
        joint_neutral_pose = torch.zeros((joint_num, 3), device=device, dtype=torch.float32)
        transform_mat_neutral_pose = torch.eye(4, device=device, dtype=torch.float32).repeat(joint_num, 1, 1)

        return mesh_neutral_pose, mesh_neutral_pose, joint_neutral_pose, transform_mat_neutral_pose

    def forward(self, sam3d_param, cam_param, is_world_coord=False):
        """Forward pass through the model."""
        device = self.triplane.device
        
        vertex_num = int(self.vertex_num)
        batch_size = 1
        
        shape_params, model_params, expr_params = self._convert_sam3d_to_mhr_params(sam3d_param, batch_size)

        self.mhr_ag.set_animate_params(
            shape_params=shape_params,
            model_params=model_params.unsqueeze(1),
            expr_params=expr_params.unsqueeze(1),
        )

        # Extract triplane features and run GSLayer forward
        tri_feat = self.extract_tri_feature()
        
        # Base prediction (pose-independent) using GSLayer
        gs_base = self.gs_decoder_base(tri_feat)  # Returns TensorDict with keys: xyz, scale, rotation, opacity, sh

        gs_tpose_dic = {
            "offset_xyz": gs_base["xyz"][None, None, ...],
            "scale": gs_base["scale"][None, None, ...],
            "rotation": gs_base["rotation"][None, None, ...],
            "opacity": gs_base["opacity"][None, None, ...],
            "sh": gs_base["sh"][None, None, ...],
        }
        gs_mesh_tpose_dic = {
            "offset_xyz": torch.zeros_like(self.mhr_ag.offset_xyz).expand(batch_size, -1, -1, -1),
            "scale": (torch.ones_like(self.mhr_ag.scale) * 5e-3).expand(batch_size, -1, -1, -1),
            "rotation": torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
                .expand_as(self.mhr_ag.rotation)
                .expand(batch_size, -1, -1, -1),
            "opacity": (torch.ones_like(self.mhr_ag.opacity) * 0.5).expand(batch_size, -1, -1, -1),
            "sh": (torch.ones_like(self.mhr_ag.sh) * 0.5).expand(batch_size, -1, -1, -1, -1),
        }

        gs_posed_base = self.mhr_ag.animate_gaussians(gs_tpose_dic, pose_indices=[0], to_colmap=True)
        gs_posed_mesh = self.mhr_ag.animate_gaussians(gs_mesh_tpose_dic, pose_indices=[0], to_colmap=True)

        mesh_posed = gs_posed_mesh.xyz[0, 0]
        if mesh_posed.shape[0] != vertex_num:
            if mesh_posed.shape[0] > vertex_num:
                mesh_posed = mesh_posed[:vertex_num]
            else:
                padding = torch.zeros((vertex_num - mesh_posed.shape[0], 3), device=device)
                mesh_posed = torch.cat([mesh_posed, padding], dim=0)
        
        mesh_posed = mesh_posed.to(device).reshape(-1, 3)

        # Extract posed base outputs
        mean_3d = gs_posed_base.xyz[0, 0].reshape(-1, 3)
        scale_base = gs_posed_base.scale[0, 0].reshape(-1, 3)
        rotation_base = gs_posed_base.rotation[0, 0].reshape(-1, 4)
        opacity_base = gs_posed_base.opacity[0, 0].reshape(-1, 1)
        sh_base = gs_posed_base.sh[0, 0] if gs_posed_base.sh is not None else None

        mean_offset = (mean_3d - mesh_posed).reshape(-1, 3)
        
        # Convert SH to RGB using view direction
        # sh_base shape: [vertex_num, 1, 3] (for sh_degree=0) or [vertex_num, (sh_degree+1)^2, 3]
        # Reshape to [vertex_num, (sh_degree+1)^2, 3] format expected by eval_sh
        if sh_base.dim() == 3:
            sh_base = sh_base.squeeze(1) if sh_base.shape[1] == 1 else sh_base
        if sh_base.dim() == 2 and sh_base.shape[-1] == 3:
            # For sh_degree=0, add dimension: [vertex_num, 3] -> [vertex_num, 1, 3]
            sh_base = sh_base.unsqueeze(1)
        # Ensure correct shape: [vertex_num, sh_coeffs, 3]
        if sh_base.shape[0] != vertex_num:
            if sh_base.shape[0] > vertex_num:
                sh_base = sh_base[:vertex_num]
            else:
                padding = torch.zeros((vertex_num - sh_base.shape[0], sh_base.shape[1], 3), device=device, dtype=sh_base.dtype)
                sh_base = torch.cat([sh_base, padding], dim=0)
        # Permute to [vertex_num, 3, sh_coeffs] format for eval_sh
        sh_base = sh_base.permute(0, 2, 1)  # [vertex_num, 3, sh_coeffs]
        
        # Compute view direction for SH evaluation
        cam_pos = torch.matmul(torch.inverse(cam_param['R']), -cam_param['t'].view(3,1)).view(1,3)
        if cam_pos.device != mean_3d.device:
            cam_pos = cam_pos.to(mean_3d.device)
        view_dir = F.normalize(mean_3d - cam_pos, p=2, dim=1)
        
        # Evaluate SH to get RGB (sh_degree=0 for now)
        sh_degree = 0  # Match GSLayer initialization
        rgb_base = torch.clamp_min(eval_sh(sh_degree, sh_base, view_dir) + 0.5, 0.0)
        rgb_base = rgb_base.reshape(-1, 3)
        
        # Refined prediction (pose-dependent) using GSLayer
        # Compute pose encoding and normal for refined prediction
        pose_encoding = torch.zeros((vertex_num, self.body_pose_dim), device=device, dtype=tri_feat.dtype)
        
        # Compute per-vertex normal
        with torch.no_grad():
            if sam_3d.face is not None and sam_3d.face.shape[0] > 0:
                try:
                    normal = Meshes(verts=mean_3d[None], faces=torch.LongTensor(sam_3d.face).to(device)[None]).verts_normals_packed().reshape(vertex_num, 3)
                    if hasattr(self, 'is_cavity') and self.is_cavity is not None:
                        is_cavity_float = self.is_cavity[:,None].float().to(device)
                        normal = normal * (1 - is_cavity_float) - normal * is_cavity_float
                except Exception as e:
                    print(f"Warning: Failed to compute normals: {e}. Using zeros.")
                    normal = torch.zeros((vertex_num, 3), device=device, dtype=mean_3d.dtype)
            else:
                normal = torch.zeros((vertex_num, 3), device=device, dtype=mean_3d.dtype)
        
        # Ensure tri_feat is correct shape
        if tri_feat.shape[0] != vertex_num:
            tri_feat = tri_feat[:vertex_num] if tri_feat.shape[0] > vertex_num else torch.cat([tri_feat, torch.zeros((vertex_num - tri_feat.shape[0], tri_feat.shape[1]), device=device, dtype=tri_feat.dtype)], dim=0)
        
        # Combine features for refined prediction
        feat_refined = torch.cat((tri_feat, pose_encoding.detach(), normal.detach()), dim=1)
        gs_refined = self.gs_decoder_refined(feat_refined)

        gs_tpose_dic_refined = {
            "offset_xyz": gs_refined["xyz"][None, None, ...],
            "scale": gs_refined["scale"][None, None, ...],
            "rotation": gs_refined["rotation"][None, None, ...],
            "opacity": gs_refined["opacity"][None, None, ...],
            "sh": gs_refined["sh"][None, None, ...],
        }
        gs_posed_refined = self.mhr_ag.animate_gaussians(gs_tpose_dic_refined, pose_indices=[0], to_colmap=True)

        mean_3d_refined = gs_posed_refined.xyz[0, 0].reshape(-1, 3)
        scale_refined = gs_posed_refined.scale[0, 0].reshape(-1, 3)
        rotation_refined = gs_posed_refined.rotation[0, 0].reshape(-1, 4)
        opacity_refined = gs_posed_refined.opacity[0, 0].reshape(-1, 1)
        sh_refined = gs_posed_refined.sh[0, 0] if gs_posed_refined.sh is not None else None

        mean_offset_offset = (mean_3d_refined - mean_3d).reshape(-1, 3)
        scale_offset = scale_refined - scale_base
        
        # Convert refined SH to RGB using view direction
        # sh_refined shape: [vertex_num, 1, 3] (for sh_degree=0) or [vertex_num, (sh_degree+1)^2, 3]
        # Reshape to [vertex_num, (sh_degree+1)^2, 3] format expected by eval_sh
        if sh_refined.dim() == 3:
            sh_refined = sh_refined.squeeze(1) if sh_refined.shape[1] == 1 else sh_refined
        if sh_refined.dim() == 2 and sh_refined.shape[-1] == 3:
            # For sh_degree=0, add dimension: [vertex_num, 3] -> [vertex_num, 1, 3]
            sh_refined = sh_refined.unsqueeze(1)
        # Ensure correct shape: [vertex_num, sh_coeffs, 3]
        if sh_refined.shape[0] != vertex_num:
            if sh_refined.shape[0] > vertex_num:
                sh_refined = sh_refined[:vertex_num]
            else:
                padding = torch.zeros((vertex_num - sh_refined.shape[0], sh_refined.shape[1], 3), device=device, dtype=sh_refined.dtype)
                sh_refined = torch.cat([sh_refined, padding], dim=0)
        # Permute to [vertex_num, 3, sh_coeffs] format for eval_sh
        sh_refined = sh_refined.permute(0, 2, 1)  # [vertex_num, 3, sh_coeffs]
        
        # Use same view direction as base (or compute from refined mean_3d)
        view_dir_refined = F.normalize(mean_3d_refined - cam_pos, p=2, dim=1)
        
        # Evaluate SH to get RGB (sh_degree=0 for now)
        rgb_refined = torch.clamp_min(eval_sh(sh_degree, sh_refined, view_dir_refined) + 0.5, 0.0)
        rgb_refined = rgb_refined.reshape(-1, 3)

        # Apply translation if provided (check for pred_cam_t or trans)
        trans_key = 'pred_cam_t' if 'pred_cam_t' in sam3d_param else 'trans'
        trans = self._extract_param(sam3d_param, trans_key, (1, 3), device)
        if trans.dim() == 2 and trans.shape[0] > 0:
            trans = trans[0]
        # Ensure trans is on same device as mean_3d
        if trans.device != mean_3d.device:
            trans = trans.to(mean_3d.device)
        mean_3d = mean_3d + trans
        mean_3d_refined = mean_3d_refined + trans

        # Transform to camera coordinates if needed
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
        
        # Ensure outputs have correct shapes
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
        
        # Validate and fix NaN/Inf values before returning
        # Fix scale (must be positive)
        scale_base = torch.clamp(torch.where(torch.isnan(scale_base) | torch.isinf(scale_base) | (scale_base <= 0), 
                                             torch.ones_like(scale_base) * 0.001, scale_base), min=0.001)
        scale_refined = torch.clamp(torch.where(torch.isnan(scale_refined) | torch.isinf(scale_refined) | (scale_refined <= 0), 
                                                torch.ones_like(scale_refined) * 0.001, scale_refined), min=0.001)
        
        # Fix rotation (normalize quaternions)
        rotation_base = torch.nn.functional.normalize(
            torch.where(torch.isnan(rotation_base) | torch.isinf(rotation_base),
                       torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=rotation_base.dtype).expand_as(rotation_base),
                       rotation_base), p=2, dim=-1, eps=1e-8)
        rotation_refined = torch.nn.functional.normalize(
            torch.where(torch.isnan(rotation_refined) | torch.isinf(rotation_refined),
                       torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=rotation_refined.dtype).expand_as(rotation_refined),
                       rotation_refined), p=2, dim=-1, eps=1e-8)
        
        # Fix opacity (must be in [0, 1])
        opacity_base = torch.clamp(torch.where(torch.isnan(opacity_base) | torch.isinf(opacity_base),
                                              torch.ones_like(opacity_base) * 0.99, opacity_base), min=0.0, max=1.0)
        opacity_refined = torch.clamp(torch.where(torch.isnan(opacity_refined) | torch.isinf(opacity_refined),
                                                 torch.ones_like(opacity_refined) * 0.99, opacity_refined), min=0.0, max=1.0)
        
        # Fix RGB (must be in [0, 1])
        rgb_base = torch.clamp(torch.where(torch.isnan(rgb_base) | torch.isinf(rgb_base),
                                          torch.zeros_like(rgb_base), rgb_base), min=0.0, max=1.0)
        rgb_refined = torch.clamp(torch.where(torch.isnan(rgb_refined) | torch.isinf(rgb_refined),
                                             torch.zeros_like(rgb_refined), rgb_refined), min=0.0, max=1.0)
        
        # Fix mean_3d (replace NaN/Inf with zeros)
        mean_3d = torch.where(torch.isnan(mean_3d) | torch.isinf(mean_3d), torch.zeros_like(mean_3d), mean_3d)
        mean_3d_refined = torch.where(torch.isnan(mean_3d_refined) | torch.isinf(mean_3d_refined), torch.zeros_like(mean_3d_refined), mean_3d_refined)

        return (
            {'mean_3d': mean_3d, 'opacity': opacity_base, 'scale': scale_base, 'rotation': rotation_base, 'rgb': rgb_base},
            {'mean_3d': mean_3d_refined, 'opacity': opacity_refined, 'scale': scale_refined, 'rotation': rotation_refined, 'rgb': rgb_refined},
            {'mean_offset': mean_offset, 'mean_offset_offset': mean_offset_offset, 'scale_offset': scale_offset, 'rgb_offset': rgb_refined - rgb_base},
            mesh_posed
        )

    def _convert_sam3d_to_mhr_params(self, sam3d_param, batch_size):
        device = self.triplane.device

        model_params_key = 'mhr_model_params' if 'mhr_model_params' in sam3d_param else 'model_params'
        model_params = self._extract_param(sam3d_param, model_params_key, (batch_size, 204), device)
        expr_params = self._extract_param(sam3d_param, 'expr_params', (batch_size, 72), device)
        shape_params = self.shape_param.to(device)[None]

        return shape_params, model_params, expr_params

    def _pack_model_params(self, global_rot, body_pose, hand_pose):
        packed = torch.cat([global_rot, body_pose, hand_pose], dim=-1)
        if packed.shape[-1] > 204:
            packed = packed[..., :204]
        elif packed.shape[-1] < 204:
            packed = F.pad(packed, (0, 204 - packed.shape[-1]))
        return packed

    def extract_tri_feature(self):
        """Extract triplane features at query points (mesh vertices).
        Uses bbox-based normalization matching F4DHuman-Priv's triplane_sampler.py
        """
        if hasattr(self, 'triplane_sampler'):
            # Use actual mesh vertices from MHR, not hardcoded file
            # The query_points should be the rest pose vertices from self.mhr_ag
            query_points = self.mhr_ag.query_points.to(self.triplane.device)
            if query_points.dim() == 2:
                query_points = query_points  # Already [V, 3]
            elif query_points.dim() == 3:
                query_points = query_points[0]  # [1, V, 3] -> [V, 3]

            self.triplane_sampler.set_query_points(query_points)
            return self.triplane_sampler.sample_triplane(self.triplane)

        device = self.triplane.device
        query_points = self.pos_enc_mesh.to(device)
        
        # Bbox-based normalization matching F4DHuman-Priv
        bbox_min = self._triplane_bbox_min.to(device)
        bbox_max = self._triplane_bbox_max.to(device)
        normalized = 2.0 * (query_points - bbox_min) / (bbox_max - bbox_min) - 1.0
        xyz = torch.clamp(normalized, -1.0, 1.0)
        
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
        
        # Concatenate and return [N, 3*C]
        tri_feat = torch.cat([feat_xy, feat_xz, feat_yz], dim=2)
        return tri_feat.squeeze(0)  # Remove batch dimension: [N, 3*C]

    def forward_geo_network(self, tri_feat, sam3d_param):

        device = self.triplane.device
        tri_feat = tri_feat.to(device)
        # Use zero pose encoding for now (simplified - ignoring pose-dependent offsets)
        # In original code, this would use body_pose converted to rotation_6d
        pose_encoding = torch.zeros((tri_feat.shape[0], self.body_pose_dim), device=device)
        geo_offset_feat = self.geo_offset_net(torch.cat((tri_feat, pose_encoding.detach()), 1))
        return self.mean_offset_offset_net(geo_offset_feat), self.scale_offset_net(geo_offset_feat)

    def forward_rgb_network(self, tri_feat, sam3d_param, cam_param, xyz):

        device = self.triplane.device
        tri_feat, xyz = tri_feat.to(device), xyz.to(device)
        # Use zero pose encoding for now (simplified - ignoring pose-dependent offsets)
        pose_encoding = torch.zeros((tri_feat.shape[0], self.body_pose_dim), device=device)
        
        # Compute per-vertex normal (detached, no gradients needed)
        with torch.no_grad():
            if sam_3d.face is not None and sam_3d.face.shape[0] > 0:
                normal = Meshes(verts=xyz[None], faces=torch.LongTensor(sam_3d.face).to(device)[None]).verts_normals_packed().reshape(xyz.shape[0], 3)
                if hasattr(self, 'is_cavity') and self.is_cavity is not None:
                    normal = normal * (1 - self.is_cavity[:,None].float().to(device)) - normal * self.is_cavity[:,None].float().to(device)
            else:
                # Compute normals from mesh if faces not available (simple approximation)
                normal = torch.zeros((xyz.shape[0], 3), device=device)
        
        # Combine triplane features with pose encoding and normal (all pose/normal detached)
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

        # Also check for mhr_model_params which would be the correct packed format
        expected_keys = ['pred_vertices', 'pred_keypoints_3d', 'pred_joint_coords', 'pred_pose_raw',
                         'pred_cam_t', 'global_rot', 'body_pose_params', 'hand_pose_params', 'shape_params',
                         'mhr_model_params', 'model_params', 'expr_params']

        for frame_idx in sam3d_outputs.keys():
            _sam3d_params[str(frame_idx)] = nn.ParameterDict({})
            output = sam3d_outputs[frame_idx]
            for key in expected_keys:
                if key in output:
                    val = output[key]
                    if isinstance(val, np.ndarray):
                        val = torch.from_numpy(val).float().cuda()
                    elif isinstance(val, torch.Tensor):
                        val = val.float().cuda()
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
