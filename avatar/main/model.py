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

# Import config first as it also sets up paths
from config import cfg

# Now import other modules
import torch
import torch.nn as nn
from torch.nn import functional as F
from nets.module_mhr import SceneGaussian, HumanGaussianMHR, SAM3DParamDict, GaussianRenderer
from nets.layer import MeshRenderer
from nets.loss import RGBLoss, SSIM, LPIPS, LaplacianReg, JointOffsetSymmetricReg, HandMeanReg, HandRGBReg, ArmRGBReg
from utils.sam import sam_3d
import copy
import cv2
import numpy as np
import shutil

class Model(nn.Module):
    def __init__(self, scene_gaussian, human_gaussian, sam3d_param_dict):
        super(Model, self).__init__()
        self.scene_gaussian = scene_gaussian
        self.human_gaussian = human_gaussian
        self.sam3d_param_dict = sam3d_param_dict
        self.gaussian_renderer = GaussianRenderer()
        if cfg.fit_pose_to_test:
            self.optimizable_params = self.sam3d_param_dict.get_optimizable_params()
        else:
            self.optimizable_params = self.scene_gaussian.get_optimizable_params() + self.human_gaussian.get_optimizable_params() 
            if sam3d_param_dict is not None:
                self.optimizable_params += self.sam3d_param_dict.get_optimizable_params()
        self.rgb_loss = RGBLoss()
        self.ssim = SSIM()
        self.lpips = LPIPS()
        # Get vertex_num from sam_3d or human_gaussian
        vertex_num = sam_3d.vertex_num if sam_3d.vertex_num is not None else (self.human_gaussian.vertex_num.item() if hasattr(self.human_gaussian, 'vertex_num') else 10475)
        face = sam_3d.face if (sam_3d.face is not None and len(sam_3d.face) > 0) else None
        self.lap_reg = LaplacianReg(vertex_num, face)
        self.joint_offset_sym_reg = JointOffsetSymmetricReg()
        self.hand_mean_reg = HandMeanReg()
        self.hand_rgb_reg = HandRGBReg()
        self.arm_rgb_reg = ArmRGBReg()
        self.eval_modules = [self.lpips]
    
    def get_sam3d_outputs(self, sam3d_param, cam_param):
        # Get mesh from SAM 3D parameters
        # SAM 3D provides vertices directly or we can reconstruct from parameters
        if 'vertices' in sam3d_param:
            mesh = sam3d_param['vertices']
            if isinstance(mesh, torch.Tensor):
                mesh = mesh.clone()
            else:
                mesh = torch.from_numpy(mesh).float().cuda()
            if mesh.dim() == 2 and mesh.shape[0] == 1:
                mesh = mesh[0]
        else:
            # Fallback: use neutral pose mesh from human_gaussian
            mesh_neutral_pose, _, _, _ = self.human_gaussian.get_neutral_pose_human(use_id_info=True)
            mesh = mesh_neutral_pose
        
        # Apply translation if available
        if 'trans' in sam3d_param:
            trans = sam3d_param['trans']
            if isinstance(trans, torch.Tensor):
                trans = trans.view(-1) if trans.dim() > 1 else trans
            else:
                trans = torch.from_numpy(trans).float().cuda()
            if trans.dim() == 1:
                mesh = mesh + trans
        
        # camera coordinate system -> world coordinate system
        mesh = torch.matmul(torch.inverse(cam_param['R']), (mesh - cam_param['t'].view(1,3)).permute(1,0)).permute(1,0)
        return mesh

    def forward(self, data, cur_itr, mode):
        batch_size = data['cam_param']['R'].shape[0]
        img_height, img_width = data['img'].shape[2:]
        
        # Determine if we should visualize (every 100 iterations)
        visualize = (cur_itr is not None) and (cur_itr % 100 == 0)
        
        # in the training, increase SH degree following the schedule
        # in the testing stage, load and use it
        if mode == 'train':
            self.scene_gaussian.set_sh_degree(cur_itr)
        
        # background color for the human-only rendering
        if mode == 'train':
            bg = torch.rand(3).float().cuda()
        else:
            bg = torch.ones((3)).float().cuda()
           
        # get assets for the rendering and render
        human_assets, human_assets_refined, human_offsets, sam3d_outputs = {}, {}, {}, []
        scene_renders, human_renders, scene_human_renders = {}, {}, {}
        human_renders_refined, scene_human_renders_refined = {}, {}
        face_renders, face_renders_refined = [], []

        for i in range(batch_size):
            
            scene_asset = self.scene_gaussian({k: v[i] for k,v in data['cam_param'].items()})
            if self.sam3d_param_dict is not None:
                sam3d_param = self.sam3d_param_dict([data['frame_idx'][i]])[0]
            else:
                raise RuntimeError("sam3d_param_dict is None. Please provide sam3d_params during model initialization.")
            human_asset, human_asset_refined, human_offset, mesh_neutral_pose = self.human_gaussian(sam3d_param, {k: v[i] for k,v in data['cam_param'].items()})
            
            # clamp scale in early of the training as garbage large scales from randomly initialized networks take HUGE GPU memory
            key_list = ['mean_3d', 'scale', 'rotation', 'rgb', 'scale_wo_clamp']
            human_asset['scale_wo_clamp'] = human_asset['scale'].clone()
            human_asset_refined['scale_wo_clamp'] = human_asset_refined['scale'].clone()
            """
            if (mode == 'train') and cfg.is_warmup:
                human_asset['scale_wo_clamp'] = human_asset['scale'].clone()
                human_asset['scale'] = torch.clamp(human_asset['scale'], max=0.001)
                human_asset_refined['scale_wo_clamp'] = human_asset_refined['scale'].clone()
                human_asset_refined['scale'] = torch.clamp(human_asset_refined['scale'], max=0.001)
                key_list += ['scale_wo_clamp']
            """

            # gather assets
            for key in key_list:
                if key not in human_assets:
                    human_assets[key] = [human_asset[key]]
                    human_assets_refined[key] = [human_asset_refined[key]]
                else:
                    human_assets[key].append(human_asset[key])
                    human_assets_refined[key].append(human_asset_refined[key])

            # gather offsets
            for key in ['mean_offset', 'mean_offset_offset', 'scale_offset', 'rgb_offset']:
                if key not in human_offsets:
                    human_offsets[key] = [human_offset[key]]
                else:
                    human_offsets[key].append(human_offset[key])
            
            # sam3d outputs
            sam3d_output = self.get_sam3d_outputs(sam3d_param, {k: v[i] for k,v in data['cam_param'].items()})
            sam3d_outputs.append(sam3d_output)
            
            # combine scene and human assets
            scene_human_asset = {}
            for key in ['mean_3d', 'opacity', 'scale', 'rotation', 'rgb']:
                scene_human_asset[key] = torch.cat((scene_asset[key].detach(), human_asset[key])) # detach scene

            # combine scene and human assets (refined)
            scene_human_asset_refined = {}
            for key in ['mean_3d', 'opacity', 'scale', 'rotation', 'rgb']:
                scene_human_asset_refined[key] = torch.cat((scene_asset[key].detach(), human_asset_refined[key])) # detach scene

            # scene render
            scene_render = self.gaussian_renderer(scene_asset, (img_height, img_width), {k: v[i] for k,v in data['cam_param'].items()})
            for key in ['img', 'mean_2d', 'is_vis', 'radius']:
                if key not in scene_renders:
                    scene_renders[key] = [scene_render[key]]
                else:
                    scene_renders[key].append(scene_render[key])
            
            # human render
            human_render = self.gaussian_renderer(human_asset, (img_height, img_width), {k: v[i] for k,v in data['cam_param'].items()}, bg)
            for key in ['img', 'mask']:
                if key not in human_renders:
                    human_renders[key] = [human_render[key]]
                else:
                    human_renders[key].append(human_render[key])
            
            # scene and human render
            scene_human_render = self.gaussian_renderer(scene_human_asset, (img_height, img_width), {k: v[i] for k,v in data['cam_param'].items()})
            for key in ['img']:
                if key not in scene_human_renders:
                    scene_human_renders[key] = [scene_human_render[key]]
                else:
                    scene_human_renders[key].append(scene_human_render[key])

            # human render (refined)
            human_render_refined = self.gaussian_renderer(human_asset_refined, (img_height, img_width), {k: v[i] for k,v in data['cam_param'].items()}, bg)
            for key in ['img', 'mask']:
                if key not in human_renders_refined:
                    human_renders_refined[key] = [human_render_refined[key]]
                else:
                    human_renders_refined[key].append(human_render_refined[key])
            
            # scene and human render (refined)
            scene_human_render_refined = self.gaussian_renderer(scene_human_asset_refined, (img_height, img_width), {k: v[i] for k,v in data['cam_param'].items()})
            for key in ['img']:
                if key not in scene_human_renders_refined:
                    scene_human_renders_refined[key] = [scene_human_render_refined[key]]
                else:
                    scene_human_renders_refined[key].append(scene_human_render_refined[key])
            
            # face render (skip for SAM 3D - can be added later if needed)
            # For now, create dummy face renders
            face_render = torch.ones((4, img_height, img_width)).float().cuda() * -1
            face_render[3] = 0  # mask channel
            face_render_refined = torch.ones((4, img_height, img_width)).float().cuda() * -1
            face_render_refined[3] = 0  # mask channel
            face_renders.append(face_render)
            face_renders_refined.append(face_render_refined)

        # aggregate assets and renders
        # do not perform any differentiable operations on mean_2d to get its gradients (we should make it the left node)
        human_assets = {k: torch.stack(v) for k,v in human_assets.items()}
        human_assets_refined = {k: torch.stack(v) for k,v in human_assets_refined.items()}
        human_offsets = {k: torch.stack(v) for k,v in human_offsets.items()}
        sam3d_outputs = torch.stack(sam3d_outputs)
        scene_renders = {k: (torch.stack(v) if k != 'mean_2d' else v) for k,v in scene_renders.items()}
        human_renders = {k: torch.stack(v) for k,v in human_renders.items()}
        scene_human_renders = {k: torch.stack(v) for k,v in scene_human_renders.items()}
        human_renders_refined = {k: torch.stack(v) for k,v in human_renders_refined.items()}
        scene_human_renders_refined = {k: torch.stack(v) for k,v in scene_human_renders_refined.items()}
        face_renders = torch.stack(face_renders)
        face_renders_refined = torch.stack(face_renders_refined)
      
        if mode == 'train':
            # track stats to densify and prune Gaussians
            stats = {'mean_2d': scene_renders['mean_2d'], 'is_vis': scene_renders['is_vis'].detach(), 'radius': scene_renders['radius'].detach()}

            # loss functions
            loss = {}
            loss['rgb_human'] = self.rgb_loss(scene_human_renders['img'], data['img'], bbox=data['bbox']) * cfg.rgb_loss_weight
            loss['ssim_human'] = (1 - self.ssim(scene_human_renders['img'], data['img'], bbox=data['bbox'])) * cfg.ssim_loss_weight
            loss['lpips_human'] = self.lpips(scene_human_renders['img'], data['img'], bbox=data['bbox']) * cfg.lpips_weight
            is_face = ((face_renders[:,:3] != -1) * (face_renders[:,3:] == 1)).float()
            loss['rgb_face'] = self.rgb_loss(scene_human_renders['img'] * (1 - is_face) + face_renders[:,:3] * is_face, data['img'], bbox=data['bbox']) * cfg.rgb_loss_weight
            loss['rgb_human_rand_bg'] = self.rgb_loss(human_renders['img'], data['img'], bbox=data['bbox'], mask=data['mask'], bg=bg[None])
            
            loss['rgb_human_refined'] = self.rgb_loss(scene_human_renders_refined['img'], data['img'], bbox=data['bbox']) * cfg.rgb_loss_weight
            loss['ssim_human_refined'] = (1 - self.ssim(scene_human_renders_refined['img'], data['img'], bbox=data['bbox'])) * cfg.ssim_loss_weight
            loss['lpips_human_refined'] = self.lpips(scene_human_renders_refined['img'], data['img'], bbox=data['bbox']) * cfg.lpips_weight
            is_face = ((face_renders_refined[:,:3] != -1) * (face_renders_refined[:,3:] == 1)).float()
            loss['rgb_face_refined'] = self.rgb_loss(scene_human_renders_refined['img'] * (1 - is_face) + face_renders_refined[:,:3] * is_face, data['img'], bbox=data['bbox']) * cfg.rgb_loss_weight
            loss['rgb_human_refined_rand_bg'] = self.rgb_loss(human_renders_refined['img'], data['img'], bbox=data['bbox'], mask=data['mask'], bg=bg[None])

            if cfg.fit_pose_to_test:
                return stats, loss

            loss['rgb_scene'] = self.rgb_loss(scene_renders['img'], data['img']) * (1 - data['mask']) * cfg.rgb_loss_weight
            loss['ssim_scene'] = (1 - self.ssim(scene_renders['img'], data['img'], mask=1-data['mask'])) * cfg.ssim_loss_weight

            vertex_num = int(self.human_gaussian.vertex_num.item()) if hasattr(self.human_gaussian, 'vertex_num') else mesh_neutral_pose.shape[0]
            weight = torch.ones((1, vertex_num, 1)).float().cuda() * 10
            if hasattr(self.human_gaussian, 'is_rhand') and hasattr(self.human_gaussian, 'is_lhand'):
                weight[:,self.human_gaussian.is_rhand,:] = 1000
                weight[:,self.human_gaussian.is_lhand,:] = 1000
            if hasattr(self.human_gaussian, 'is_face'):
                weight[:,self.human_gaussian.is_face,:] = 1
            if hasattr(self.human_gaussian, 'is_face_expr'):
                weight[:,self.human_gaussian.is_face_expr,:] = 10
            loss['gaussian_mean_reg'] = (human_offsets['mean_offset'] ** 2 + human_offsets['mean_offset_offset'] ** 2) * weight
            if hasattr(self.human_gaussian, 'is_lhand') and hasattr(self.human_gaussian, 'is_rhand'):
                loss['gaussian_mean_hand_reg'] = self.hand_mean_reg(mesh_neutral_pose, human_offsets['mean_offset'], self.human_gaussian.is_lhand, self.human_gaussian.is_rhand) + self.hand_mean_reg(mesh_neutral_pose, human_offsets['mean_offset_offset'], self.human_gaussian.is_lhand, self.human_gaussian.is_rhand)
            weight = torch.ones((1, vertex_num, 1)).float().cuda()
            if hasattr(self.human_gaussian, 'is_rhand') and hasattr(self.human_gaussian, 'is_lhand'):
                weight[:,self.human_gaussian.is_rhand,:] = 1000 
                weight[:,self.human_gaussian.is_lhand,:] = 1000
            if hasattr(self.human_gaussian, 'is_face_expr'):
                weight[:,self.human_gaussian.is_face_expr,:] = 10
            if hasattr(self.human_gaussian, 'is_cavity'):
                weight[:,self.human_gaussian.is_cavity,:] = 0
            if cfg.is_warmup:
                loss['gaussian_scale_reg'] = (human_assets['scale_wo_clamp'] ** 2 + human_offsets['scale_offset'] ** 2) * weight
            else:
                loss['gaussian_scale_reg'] = (human_assets['scale'] ** 2 + human_offsets['scale_offset'] ** 2) * weight
            
            weight = torch.ones((1, vertex_num, 1)).float().cuda()
            if hasattr(self.human_gaussian, 'is_face_expr'):
                weight[:,self.human_gaussian.is_face_expr,:] = 50
            if hasattr(self.human_gaussian, 'is_cavity'):
                weight[:,self.human_gaussian.is_cavity,:] = 0.1
            loss['lap_mean'] = (self.lap_reg(mesh_neutral_pose[None,:,:].detach() + human_offsets['mean_offset'], mesh_neutral_pose[None,:,:].detach()) + \
                                self.lap_reg(mesh_neutral_pose[None,:,:].detach() + human_offsets['mean_offset'] + human_offsets['mean_offset_offset'], mesh_neutral_pose[None,:,:].detach())) * 100000 * weight
            weight = torch.ones((1, vertex_num, 1)).float().cuda() * 10
            if hasattr(self.human_gaussian, 'is_rhand') and hasattr(self.human_gaussian, 'is_lhand'):
                weight[:,self.human_gaussian.is_rhand,:] = 10
                weight[:,self.human_gaussian.is_lhand,:] = 10
            if hasattr(self.human_gaussian, 'is_face_expr'):
                weight[:,self.human_gaussian.is_face_expr,:] = 0
            loss['lap_scale'] = (self.lap_reg(human_assets['scale'], None) + self.lap_reg(human_assets_refined['scale'], None)) * 100000 * weight
            weight = torch.ones((1, vertex_num, 1)).float().cuda() * 0.1
            if hasattr(self.human_gaussian, 'is_rhand') and hasattr(self.human_gaussian, 'is_lhand'):
                weight[:,self.human_gaussian.is_rhand,:] = 100
                weight[:,self.human_gaussian.is_lhand,:] = 100
            loss['lap_rgb'] = (self.lap_reg(human_assets['rgb'], None) + self.lap_reg(human_assets_refined['rgb'], None)) * weight

            if hasattr(self.human_gaussian, 'is_rhand') and hasattr(self.human_gaussian, 'is_lhand'):
                loss['hand_rgb_reg'] = (self.hand_rgb_reg(human_assets['rgb'], self.human_gaussian.is_rhand, self.human_gaussian.is_lhand) + self.hand_rgb_reg(human_assets_refined['rgb'], self.human_gaussian.is_rhand, self.human_gaussian.is_lhand)) * 0.01
            if hasattr(self.human_gaussian, 'skinning_weight'):
                is_upper_arm, is_lower_arm = sam_3d.get_arm(mesh_neutral_pose, self.human_gaussian.skinning_weight) if hasattr(sam_3d, 'get_arm') else (None, None)
                if is_upper_arm is not None and is_lower_arm is not None:
                    loss['arm_rgb_reg'] = (self.arm_rgb_reg(mesh_neutral_pose, is_upper_arm, is_lower_arm, human_assets['rgb']) + self.arm_rgb_reg(mesh_neutral_pose, is_upper_arm, is_lower_arm, human_assets_refined['rgb'])) * 0.1

            if hasattr(sam_3d, 'joint_num') and hasattr(sam_3d, 'joint_part'):

                weight = torch.ones((sam_3d.joint_num, 3)).float().cuda()
                if 'lhand' in sam_3d.joint_part:
                    weight[list(sam_3d.joint_part['lhand']),:] = 10
                if 'rhand' in sam_3d.joint_part:
                    weight[list(sam_3d.joint_part['rhand']),:] = 10
                if hasattr(sam_3d, 'joint_offset') and sam_3d.joint_offset is not None:
                    loss['joint_offset_reg'] = (self.human_gaussian.joint_offset - sam_3d.joint_offset.cuda()) ** 2 * weight
                else:
                    loss['joint_offset_reg'] = (self.human_gaussian.joint_offset ** 2) * weight
                loss['joint_offset_sym_reg'] = self.joint_offset_sym_reg(self.human_gaussian.joint_offset)

            # Save rendered images if it's a checkpoint iteration (every 100 iterations)
            if visualize:
                self._save_rendered_images(scene_renders, human_renders, scene_human_renders, 
                                         human_renders_refined, scene_human_renders_refined,
                                         face_renders, face_renders_refined, data, cur_itr)

            return stats, loss

        else:
            out = {}
            out['scene_img'] = scene_renders['img']
            out['human_img'] = human_renders['img']
            out['scene_human_img'] = scene_human_renders['img']
            out['human_img_refined'] = human_renders_refined['img']
            out['scene_human_img_refined'] = scene_human_renders_refined['img']
            out['sam3d_mesh'] = sam3d_outputs

            is_face = (face_renders[:,:3] != -1).float() * face_renders[:,3:]
            out['human_face_img'] = human_renders['img'] * (1 - is_face) + face_renders[:,:3] * is_face
            is_face = (face_renders_refined[:,:3] != -1).float() * face_renders_refined[:,3:]
            out['human_face_img_refined'] = human_renders_refined['img'] * (1 - is_face) + face_renders_refined[:,:3] * is_face
            
            is_fg = human_renders['mask'] > 0.9
            out['scene_human_img_composed'] = is_fg * human_renders['img'] + (1 - is_fg.float()) * scene_human_renders['img']
            is_fg = human_renders_refined['mask'] > 0.9
            out['scene_human_img_refined_composed'] = is_fg * human_renders_refined['img'] + (1 - is_fg.float()) * scene_human_renders_refined['img']
            
            # Save rendered images if it's a checkpoint iteration (every 100 iterations)
            if visualize:
                self._save_rendered_images(scene_renders, human_renders, scene_human_renders, 
                                         human_renders_refined, scene_human_renders_refined,
                                         face_renders, face_renders_refined, data, cur_itr)
            
            return out
    
    def _save_rendered_images(self, scene_renders, human_renders, scene_human_renders, 
                             human_renders_refined, scene_human_renders_refined,
                             face_renders, face_renders_refined, data, cur_itr):
        """Save rendered images to test_check folder after every 100 iterations"""
        save_root_path = cfg.test_check_dir
        # Ensure directory exists
        os.makedirs(save_root_path, exist_ok=True)
        
        # Create subdirectory for this iteration checkpoint
        iter_dir = osp.join(save_root_path, f'iter_{cur_itr}')
        os.makedirs(iter_dir, exist_ok=True)
        
        batch_size = data['img'].shape[0]
        
        # Convert renders to numpy format
        scene_img = scene_renders['img'].detach().cpu().numpy()
        human_img = human_renders['img'].detach().cpu().numpy()
        scene_human_img = scene_human_renders['img'].detach().cpu().numpy()
        human_img_refined = human_renders_refined['img'].detach().cpu().numpy()
        scene_human_img_refined = scene_human_renders_refined['img'].detach().cpu().numpy()
        
        is_face = (face_renders[:,:3] != -1).float() * face_renders[:,3:]
        human_face_img = (human_renders['img'] * (1 - is_face) + face_renders[:,:3] * is_face).detach().cpu().numpy()
        is_face_refined = (face_renders_refined[:,:3] != -1).float() * face_renders_refined[:,3:]
        human_face_img_refined = (human_renders_refined['img'] * (1 - is_face_refined) + face_renders_refined[:,:3] * is_face_refined).detach().cpu().numpy()
        
        is_fg = human_renders['mask'] > 0.9
        scene_human_img_composed = (is_fg * human_renders['img'] + (1 - is_fg.float()) * scene_human_renders['img']).detach().cpu().numpy()
        is_fg_refined = human_renders_refined['mask'] > 0.9
        scene_human_img_refined_composed = (is_fg_refined * human_renders_refined['img'] + (1 - is_fg_refined.float()) * scene_human_renders_refined['img']).detach().cpu().numpy()
        
        for i in range(batch_size):
            frame_idx = int(data['frame_idx'][i])
            
            # Save all rendered images
            cv2.imwrite(osp.join(iter_dir, f'{frame_idx}_scene.png'), scene_img[i].transpose(1,2,0)[:,:,::-1]*255)
            cv2.imwrite(osp.join(iter_dir, f'{frame_idx}_human.png'), human_img[i].transpose(1,2,0)[:,:,::-1]*255)
            cv2.imwrite(osp.join(iter_dir, f'{frame_idx}_scene_human.png'), scene_human_img[i].transpose(1,2,0)[:,:,::-1]*255)
            cv2.imwrite(osp.join(iter_dir, f'{frame_idx}_human_refined.png'), human_img_refined[i].transpose(1,2,0)[:,:,::-1]*255)
            cv2.imwrite(osp.join(iter_dir, f'{frame_idx}_scene_human_refined.png'), scene_human_img_refined[i].transpose(1,2,0)[:,:,::-1]*255)
            cv2.imwrite(osp.join(iter_dir, f'{frame_idx}_human_face.png'), human_face_img[i].transpose(1,2,0)[:,:,::-1]*255)
            cv2.imwrite(osp.join(iter_dir, f'{frame_idx}_human_face_refined.png'), human_face_img_refined[i].transpose(1,2,0)[:,:,::-1]*255)
            cv2.imwrite(osp.join(iter_dir, f'{frame_idx}_scene_human_composed.png'), scene_human_img_composed[i].transpose(1,2,0)[:,:,::-1]*255)
            cv2.imwrite(osp.join(iter_dir, f'{frame_idx}_scene_human_refined_composed.png'), scene_human_img_refined_composed[i].transpose(1,2,0)[:,:,::-1]*255)
            
            # Save ground truth image (only save once per frame)
            orig_dir = osp.join(save_root_path, 'originals')
            os.makedirs(orig_dir, exist_ok=True)
            orig_filename = f'{frame_idx}_gt.png'
            orig_path = osp.join(orig_dir, orig_filename)
            if not osp.exists(orig_path):
                cv2.imwrite(orig_path, data['img'][i].cpu().numpy().transpose(1,2,0)[:,:,::-1]*255)
        
        print(f'Saved rendered images at iteration {cur_itr} to {iter_dir}')
    
    def adjust_gaussians(self, track, gaussian, cur_itr, optimizer):
        batch_size = track['mean_2d_grad'].shape[0]
        
        # keep track of max radius in image-space for pruning
        for i in range(batch_size):
            gaussian.radius_max[track['is_vis'][i]] = torch.maximum(gaussian.radius_max[track['is_vis'][i]], track['radius'][i][track['is_vis'][i]])
            gaussian.track_stats(track['mean_2d_grad'][i], track['is_vis'][i])

        if (cur_itr > cfg.densify_start_itr) and (cur_itr % cfg.densify_interval == 0):
            size_threshold = 20 if cur_itr > cfg.opacity_reset_interval else None
            gaussian.densify_and_prune(size_threshold, optimizer)
        
        if (cur_itr > 0) and (cur_itr % cfg.opacity_reset_interval == 0):
            gaussian.reset_opacity(optimizer)
    
def get_model(scene, cam_dist, scene_point_num, sam3d_params, avg_shape_param=None):
    scene_gaussian = SceneGaussian()
    with torch.no_grad():
        if (scene is not None) and (scene_point_num is None):
            scene_gaussian.init_from_point_cloud(scene[:,:3], scene[:,3:], cam_dist)
        elif (scene is None) and (scene_point_num is not None):
            scene_gaussian.init_from_point_num(scene_point_num)
        else:
            assert 0, 'Unsupported initialization'

    human_gaussian = HumanGaussianMHR(avg_shape_param=avg_shape_param)
    with torch.no_grad():
        human_gaussian.init()
    
    if sam3d_params is not None:
        sam3d_param_dict = SAM3DParamDict()
        with torch.no_grad():
            sam3d_param_dict.init(sam3d_params)
    else:
        sam3d_param_dict = None

    model = Model(scene_gaussian, human_gaussian, sam3d_param_dict)
    return model
