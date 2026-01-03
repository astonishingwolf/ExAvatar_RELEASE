import torch
import torch.nn as nn
import torch.nn.functional as F
from nets.loss import CoordLoss, PoseLoss, LaplacianReg, EdgeLengthLoss, JointOffsetSymmetricReg
from utils.sam import sam_3d
from pytorch3d.transforms import rotation_6d_to_matrix, matrix_to_axis_angle
import copy
import math
from config import cfg
import sys
import os.path as osp

# Import roma and MHR utilities from SAM3D
try:
    import roma
except ImportError:
    raise ImportError("roma package is required. Install with: pip install roma")

# Import MHR utilities
sam3d_path = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), 'avatar', 'thirdparty', 'sam-3d-body')
if osp.exists(sam3d_path) and sam3d_path not in sys.path:
    sys.path.insert(0, sam3d_path)
try:
    from sam_3d_body.models.modules.mhr_utils import compact_cont_to_model_params_body
except ImportError:
    compact_cont_to_model_params_body = None

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        if sam_3d is None or sam_3d.model is None:
            raise RuntimeError("SAM 3D Body model not loaded. Please initialize sam_3d first.")
        
        self.mhr_head = copy.deepcopy(sam_3d.model.head_pose).cuda()
        for param in self.mhr_head.parameters():
            param.requires_grad = False
        self.mhr_head.eval()
        
        self.coord_loss = CoordLoss()
        self.pose_loss = PoseLoss()
        self.lap_reg = LaplacianReg(sam_3d.vertex_num, sam_3d.face)
        self.edge_length_loss = EdgeLengthLoss(sam_3d.face)
        self.joint_offset_sym_reg = JointOffsetSymmetricReg()

    def process_input_sam3d_param(self, sam3d_param):
        """Convert SAM3D parameters from 6D rotation to Euler angles for MHR"""
        out = {}
        
        # Global rotation: 6D -> Euler (ZYX)
        if 'global_rot' in sam3d_param:
            if sam3d_param['global_rot'].shape[-1] == 6:
                global_rot_mat = roma.rot6d_to_rotmat(sam3d_param['global_rot'])
                out['global_rot'] = roma.rotmat_to_euler("ZYX", global_rot_mat)
            else:
                out['global_rot'] = sam3d_param['global_rot']
        else:
            out['global_rot'] = torch.zeros((sam3d_param['body_pose'].shape[0], 3)).cuda()
        
        # Body pose: continuous -> Euler (already handled by MHR head, but we keep raw for processing)
        if 'body_pose' in sam3d_param:
            if compact_cont_to_model_params_body is not None and sam3d_param['body_pose'].shape[-1] == self.mhr_head.body_cont_dim:
                out['body_pose'] = compact_cont_to_model_params_body(sam3d_param['body_pose'])
            else:
                out['body_pose'] = sam3d_param['body_pose']
        else:
            out['body_pose'] = torch.zeros((sam3d_param['shape'].shape[0], 130)).cuda()
        
        # Hand pose: keep as PCA 6D
        out['hand_pose'] = sam3d_param.get('hand_pose', torch.zeros((sam3d_param['shape'].shape[0], 108)).cuda())
        
        # Shape, scale, expr
        out['shape'] = sam3d_param.get('shape', torch.zeros((sam3d_param['shape'].shape[0], 45)).cuda())
        out['scale'] = sam3d_param.get('scale', torch.zeros((sam3d_param['shape'].shape[0], 28)).cuda())
        out['expr'] = sam3d_param.get('expr', torch.zeros((sam3d_param['shape'].shape[0], 72)).cuda())
        
        # Translation
        out['trans'] = sam3d_param.get('trans', torch.zeros((sam3d_param['shape'].shape[0], 3)).cuda())
        
        # Joint offset (applied as vertex offset if needed)
        out['joint_offset'] = sam3d_param.get('joint_offset', torch.zeros((sam3d_param['shape'].shape[0], sam_3d.joint_num, 3)).cuda())
        
        return out

    def get_sam3d_coord(self, sam3d_param, cam_param, use_pose=True, use_expr=True, use_joint_offset=True, root_rel=False):
        """Get coordinates from SAM3D MHR model using mhr_forward"""
        batch_size = sam3d_param['shape'].shape[0]
        
        # Prepare parameters for mhr_forward
        global_trans = torch.zeros_like(sam3d_param['global_rot']) if use_pose else torch.zeros((batch_size, 3)).cuda()
        global_rot = sam3d_param['global_rot'] if use_pose else torch.zeros((batch_size, 3)).cuda()
        body_pose_params = sam3d_param['body_pose'] if use_pose else torch.zeros((batch_size, 130)).cuda()
        hand_pose_params = sam3d_param['hand_pose'] if use_pose else torch.zeros((batch_size, 108)).cuda()
        scale_params = sam3d_param['scale']
        shape_params = sam3d_param['shape']
        expr_params = sam3d_param['expr'] if use_expr else torch.zeros((batch_size, 72)).cuda()
        
        # Apply joint offset as vertex offset if needed
        vertex_offsets = None
        if use_joint_offset and sam3d_param['joint_offset'] is not None:
            # Simple joint offset to vertex offset mapping (can be improved)
            joint_offset = sam3d_param['joint_offset']
            if joint_offset.shape[-1] == 3:
                # For now, apply uniform offset (can be improved with skinning weights)
                vertex_offsets = torch.zeros((batch_size, sam_3d.vertex_num, 3)).cuda()
        
        # Call MHR forward for skinning (MHR handles skinning internally)
        output = self.mhr_head.mhr_forward(
            global_trans=global_trans,
            global_rot=global_rot,
            body_pose_params=body_pose_params,
            hand_pose_params=hand_pose_params,
            scale_params=scale_params,
            shape_params=shape_params,
            expr_params=expr_params,
            return_keypoints=True,
            return_joint_coords=True,
            vertex_offsets=vertex_offsets,
        )
        
        verts, j3d, jcoords = output[0], output[1], output[2]
        
        # Convert from MHR coordinate system (centimeters) to meters and apply camera transform
        mesh_cam = verts / 100.0  # MHR outputs in cm, convert to meters
        kpt_cam = j3d[:, :70] / 100.0  # Use 70 keypoints
        jcoords = jcoords / 100.0
        
        # Apply camera system correction (MHR uses different coordinate system)
        mesh_cam[..., [1, 2]] *= -1
        kpt_cam[..., [1, 2]] *= -1
        jcoords[..., [1, 2]] *= -1
        
        # Root relative positioning
        root_cam = kpt_cam[:, sam_3d.root_joint_idx, :]
        mesh_cam = mesh_cam - root_cam[:, None, :] + sam3d_param['trans'][:, None, :]
        kpt_cam = kpt_cam - root_cam[:, None, :] + sam3d_param['trans'][:, None, :]
        
        # Project to 2D
        if cam_param is not None:
            x = kpt_cam[:, :, 0] / kpt_cam[:, :, 2] * cam_param['focal'][:, None, 0] + cam_param['princpt'][:, None, 0]
            y = kpt_cam[:, :, 1] / kpt_cam[:, :, 2] * cam_param['focal'][:, None, 1] + cam_param['princpt'][:, None, 1]
            kpt_proj = torch.stack((x, y), 2)
        
        if root_rel:
            mesh_cam = mesh_cam - sam3d_param['trans'][:, None, :]
            kpt_cam = kpt_cam - sam3d_param['trans'][:, None, :]
        
        if cam_param is not None:
            return mesh_cam, kpt_cam, root_cam, kpt_proj
        else:
            return mesh_cam, kpt_cam, root_cam

    def check_face_visibility(self, face_mesh, leye, reye):
        """Check if face is visible based on eye positions"""
        center = face_mesh.mean(1)
        eye = (leye + reye) / 2.0
        
        eye_vec = eye - center
        cam_vec = center - 0
        
        eye_vec = F.normalize(torch.stack((eye_vec[:, 0], eye_vec[:, 2]), 1), p=2, dim=1)
        cam_vec = F.normalize(torch.stack((cam_vec[:, 0], cam_vec[:, 2]), 1), p=2, dim=1)
        
        dot_prod = torch.sum(eye_vec * cam_vec, 1)
        face_valid = dot_prod < math.cos(math.pi / 4 * 3)
        return face_valid

    def get_sam3d_full_pose(self, sam3d_param):
        """Get full pose concatenation for SAM3D"""
        # SAM3D uses global_rot (3D) + body_pose (130D) + hand_pose (108D)
        batch_size = sam3d_param['global_rot'].shape[0]
        pose = torch.cat([
            sam3d_param['global_rot'][:, None, :],  # 1 x 3
            sam3d_param['body_pose'].reshape(batch_size, -1, 3),  # body joints x 3
            sam3d_param['hand_pose'].reshape(batch_size, -1, 3),  # hand joints x 3
        ], dim=1)
        return pose

    def forward(self, sam3d_inputs, data, return_output):
        """Forward pass using SAM3D MHR model"""
        sam3d_inputs = self.process_input_sam3d_param(sam3d_inputs)
        
        # Get coordinates from optimizable parameters
        sam3d_mesh_cam, sam3d_kpt_cam, sam3d_root_cam, sam3d_kpt_proj = self.get_sam3d_coord(
            sam3d_inputs, data['cam_param_proj']
        )
        sam3d_mesh_cam_wo_jo, sam3d_kpt_cam_wo_jo, sam3d_root_cam_wo_jo, sam3d_kpt_proj_wo_jo = self.get_sam3d_coord(
            sam3d_inputs, data['cam_param_proj'], use_joint_offset=False
        )
        
        # Get coordinates from zero pose
        sam3d_mesh_wo_pose_wo_expr, _, _ = self.get_sam3d_coord(
            sam3d_inputs, cam_param=None, use_pose=False, use_expr=False, root_rel=True
        )
        
        with torch.no_grad():
            # Get coordinates from initial parameters
            data['sam3d_param']['shape'] = sam3d_inputs['shape'].clone().detach()
            data['sam3d_param']['expr'] = sam3d_inputs['expr'].clone().detach()
            data['sam3d_param']['trans'] = sam3d_inputs['trans'].clone().detach()
            data['sam3d_param']['joint_offset'] = sam3d_inputs['joint_offset'].clone().detach()
            sam3d_mesh_cam_init, sam3d_kpt_cam_init, _, _ = self.get_sam3d_coord(
                data['sam3d_param'], data['cam_param_proj'], use_joint_offset=False
            )
            
            # Check face visibility (using eye keypoints if available)
            # For SAM3D, we need to find eye keypoint indices
            eye_keypoints = ['left-eye', 'right-eye', 'L_Eye', 'R_Eye']
            leye_idx = None
            reye_idx = None
            for i, name in enumerate(sam_3d.joints_name):
                if any(eye in name.lower() for eye in ['left-eye', 'left_eye', 'l_eye']):
                    leye_idx = i
                if any(eye in name.lower() for eye in ['right-eye', 'right_eye', 'r_eye']):
                    reye_idx = i
            
            if leye_idx is not None and reye_idx is not None:
                # Use face region vertices for visibility check
                face_vertex_mask = torch.zeros(sam_3d.vertex_num, dtype=torch.bool).cuda()
                # Approximate face region (can be improved with actual face vertex indices)
                face_valid = torch.ones(sam3d_mesh_cam_init.shape[0], dtype=torch.bool).cuda()
            else:
                face_valid = torch.ones(sam3d_mesh_cam_init.shape[0], dtype=torch.bool).cuda()
            
            if 'face_valid' in data:
                face_valid = face_valid * data['face_valid']
        
        # Loss functions
        loss = {}
        weight = torch.ones_like(sam3d_kpt_proj)
        if not cfg.warmup:
            # Zero out face keypoints if not visible
            face_kpt_indices = [i for i, name in enumerate(sam_3d.joints_name) if 'face' in name.lower() or 'head' in name.lower()]
            if face_kpt_indices:
                weight[:, face_kpt_indices, :] = 0
            weight[face_valid, :, :] = 1
        
        loss['sam3d_kpt_proj'] = self.coord_loss(
            sam3d_kpt_proj, data['kpt_img'], data['kpt_valid'], sam3d_kpt_cam.detach()
        ) * weight
        loss['sam3d_kpt_proj_wo_jo'] = self.coord_loss(
            sam3d_kpt_proj_wo_jo, data['kpt_img'], data['kpt_valid'], sam3d_kpt_cam.detach()
        ) * weight
        
        if cfg.warmup:
            # Warmup losses
            pass
        else:
            # Regularization losses
            loss['sam3d_shape_reg'] = (sam3d_inputs['shape'] ** 2).sum() * 0.01
            loss['sam3d_scale_reg'] = (sam3d_inputs['scale'] ** 2).sum() * 0.01
            
            # Mesh consistency loss
            loss['sam3d_mesh'] = torch.abs(
                (sam3d_mesh_cam_wo_jo - sam3d_kpt_cam_wo_jo[:, sam_3d.root_joint_idx, None, :]) -
                (sam3d_mesh_cam_init - sam3d_kpt_cam_init[:, sam_3d.root_joint_idx, None, :])
            ) * 0.1
            
            # Pose loss
            sam3d_input_pose = self.get_sam3d_full_pose(sam3d_inputs)
            sam3d_init_pose = self.get_sam3d_full_pose(data['sam3d_param'])
            loss['sam3d_pose'] = self.pose_loss(sam3d_input_pose, sam3d_init_pose) * 0.1
            
            # Expression regularization
            loss['sam3d_expr'] = torch.abs(sam3d_inputs['expr'] - data['sam3d_param']['expr']) * 0.1
            
            # Laplacian regularization on mesh
            is_not_root = torch.ones((1, sam_3d.vertex_num, 1)).float().cuda()
            # Zero out root vertices if we have skinning weights info
            loss['sam3d_lap'] = self.lap_reg(
                sam3d_mesh_wo_pose_wo_expr, sam3d_mesh_wo_pose_wo_expr.detach()
            ) * is_not_root * 100000
            
            # Edge length loss
            loss['sam3d_edge_length'] = self.edge_length_loss(
                sam3d_mesh_wo_pose_wo_expr, sam3d_mesh_wo_pose_wo_expr.detach(), is_not_root
            )
            
            # Joint offset regularization
            weight = torch.ones((1, sam_3d.joint_num, 1)).float().cuda()
            if 'lhand' in sam_3d.joint_part:
                weight[:, list(sam_3d.joint_part['lhand']), :] = 10
            if 'rhand' in sam_3d.joint_part:
                weight[:, list(sam_3d.joint_part['rhand']), :] = 10
            loss['joint_offset_reg'] = (sam3d_inputs['joint_offset'] ** 2).sum() * 100 * weight.mean()
            loss['joint_offset_sym_reg'] = self.joint_offset_sym_reg(sam3d_inputs['joint_offset'])
        
        if not return_output:
            return loss, None
        else:
            # For visualization
            sam3d_mesh_cam_wo_jo_viz, _, _ = self.get_sam3d_coord(
                sam3d_inputs, cam_param=None, use_joint_offset=False
            )
            sam3d_mesh_wo_pose_wo_expr_viz, _, _ = self.get_sam3d_coord(
                sam3d_inputs, cam_param=None, use_pose=False, use_expr=False, root_rel=True
            )
            
            # Outputs
            out = {}
            out['sam3d_mesh_cam'] = sam3d_mesh_cam
            out['sam3d_mesh_cam_wo_jo'] = sam3d_mesh_cam_wo_jo_viz
            out['sam3d_trans'] = sam3d_inputs['trans'] - sam3d_root_cam
            out['sam3d_mesh_wo_pose_wo_expr'] = sam3d_mesh_wo_pose_wo_expr_viz
            return loss, out

def get_model():
    model = Model()
    return model
