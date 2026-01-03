import os
import os.path as osp
import numpy as np
import torch
import math

try:
    sam3d_path = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), 'thirdparty', 'sam-3d-body')
    if osp.exists(sam3d_path):
        import sys
        sys.path.insert(0, sam3d_path)
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    from sam_3d_body.metadata.mhr70 import mhr_names
    SAM3D_AVAILABLE = True
except ImportError:
    SAM3D_AVAILABLE = False
    mhr_names = []

try:
    from pytorch3d.structures import Meshes
    PYTORCH3D_AVAILABLE = True
except ImportError:
    PYTORCH3D_AVAILABLE = False
    Meshes = None


# Global variables for SAM3D checkpoint and MHR paths
SAM3D_CHECKPOINT_PATH = None
SAM3D_MHR_PATH = None

def _init_sam3d_paths():
    """Initialize global SAM3D checkpoint and MHR paths from environment or default locations."""
    global SAM3D_CHECKPOINT_PATH, SAM3D_MHR_PATH
    
    # Try environment variables first
    SAM3D_CHECKPOINT_PATH = os.environ.get('SAM3D_CHECKPOINT_PATH', None)
    SAM3D_MHR_PATH = os.environ.get('SAM3D_MHR_PATH', None)
    
    # If checkpoint not set, search for default checkpoints
    if SAM3D_CHECKPOINT_PATH is None:
        sam3d_repo_path = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), 'thirdparty', 'sam-3d-body')
        for ckpt_name in ['sam-3d-body-dinov3', 'sam-3d-body-vith']:
            ckpt_path = osp.join(sam3d_repo_path, 'checkpoints', ckpt_name, 'model.ckpt')
            if osp.exists(ckpt_path):
                SAM3D_CHECKPOINT_PATH = ckpt_path
                break
    
    # If MHR path not set but checkpoint is found, try to find MHR path
    if SAM3D_MHR_PATH is None and SAM3D_CHECKPOINT_PATH is not None:
        # Try relative to checkpoint path
        mhr_default = osp.join(osp.dirname(SAM3D_CHECKPOINT_PATH), 'assets', 'mhr_model.pt')
        if osp.exists(mhr_default):
            SAM3D_MHR_PATH = mhr_default
        else:
            # Try parent directory
            mhr_default = osp.join(osp.dirname(osp.dirname(SAM3D_CHECKPOINT_PATH)), 'assets', 'mhr_model.pt')
            if osp.exists(mhr_default):
                SAM3D_MHR_PATH = mhr_default

# Initialize paths at module load time
_init_sam3d_paths()


class SAM3D(object):

    def __init__(self, checkpoint_path=None, mhr_path=None, device='cuda'):
        if not SAM3D_AVAILABLE:
            raise ImportError("SAM 3D Body is not available.")
        
        self.device = torch.device(device) if torch.cuda.is_available() else torch.device('cpu')
        self.checkpoint_path = checkpoint_path or SAM3D_CHECKPOINT_PATH
        self.mhr_path = mhr_path or SAM3D_MHR_PATH
        
        if self.checkpoint_path and osp.exists(self.checkpoint_path):
            self.model, self.model_cfg = load_sam_3d_body(self.checkpoint_path, device=self.device, mhr_path=self.mhr_path)
            self.estimator = SAM3DBodyEstimator(self.model, self.model_cfg, None, None, None)
            self.face = self.estimator.faces
            self.vertex_num = int(np.max(self.face)) + 1 if self.face is not None else None
        else:
            self.model = None
            self.model_cfg = None
            self.estimator = None
            self.face = None
            self.vertex_num = None
        
        self.joint_num = 70
        self.joints_name = tuple(mhr_names[:70]) if SAM3D_AVAILABLE else tuple()
        self.root_joint_idx = self.joints_name.index('pelvis') if 'pelvis' in self.joints_name else 0
        
        body_start = self.joints_name.index('left-shoulder') if 'left-shoulder' in self.joints_name else 0
        body_end = self.joints_name.index('right-heel') if 'right-heel' in self.joints_name else len(self.joints_name) - 1
        lhand_start = self.joints_name.index('left-wrist') if 'left-wrist' in self.joints_name else 0
        lhand_end = self.joints_name.index('left-pinky-third-joint') if 'left-pinky-third-joint' in self.joints_name else len(self.joints_name) - 1
        rhand_start = self.joints_name.index('right-wrist') if 'right-wrist' in self.joints_name else 0
        rhand_end = self.joints_name.index('right-pinky-third-joint') if 'right-pinky-third-joint' in self.joints_name else len(self.joints_name) - 1
        
        self.joint_part = {
            'body': range(body_start, body_end + 1),
            'lhand': range(lhand_start, lhand_end + 1),
            'rhand': range(rhand_start, rhand_end + 1)
        }
        
        self.neutral_body_pose = torch.zeros((len(self.joint_part['body'])-1, 3))
        self.neutral_lhand_pose = torch.zeros((len(self.joint_part['lhand']), 3))
        self.neutral_rhand_pose = torch.zeros((len(self.joint_part['rhand']), 3))
        self.vertex_num_upsampled = None
        self.shape_param = None
        self.face_offset = None
        self.joint_offset = None
        # breakpoint()
    
    def load_model(self, checkpoint_path=None, mhr_path=None):
        
        # Use global defaults if not provided
        if checkpoint_path is None:
            checkpoint_path = self.checkpoint_path or SAM3D_CHECKPOINT_PATH
        if mhr_path is None:
            mhr_path = self.mhr_path or SAM3D_MHR_PATH
        
        # If MHR path still not set but checkpoint is available, try to find it
        if mhr_path is None and checkpoint_path:
            mhr_path = osp.join(osp.dirname(checkpoint_path), 'assets', 'mhr_model.pt')
            if not osp.exists(mhr_path):
                mhr_path = osp.join(osp.dirname(osp.dirname(checkpoint_path)), 'assets', 'mhr_model.pt')
        
        if checkpoint_path and osp.exists(checkpoint_path):
            self.model, self.model_cfg = load_sam_3d_body(checkpoint_path, device=self.device, mhr_path=mhr_path)
            self.estimator = SAM3DBodyEstimator(self.model, self.model_cfg, None, None, None)
            self.face = self.estimator.faces
            self.vertex_num = int(np.max(self.face)) + 1 if self.face is not None else None
            self.checkpoint_path = checkpoint_path
            self.mhr_path = mhr_path

        # breakpoint()

    def set_id_info(self, shape_param=None, face_offset=None, joint_offset=None):
        self.shape_param = shape_param
        self.face_offset = face_offset
        self.joint_offset = joint_offset
    
    def get_joint_offset(self, joint_offset):
        if joint_offset is None:
            raise ValueError("Joint offset is None")
        
        joint_offset = torch.as_tensor(joint_offset, dtype=torch.float32, device=self.device)
        weight = torch.ones((1, self.joint_num, 1), device=self.device)
        weight[:, self.root_joint_idx, :] = 0
        
        return joint_offset * weight
    
    def process_image(self, image_path_or_array, bboxes=None, masks=None, cam_int=None, use_mask=False, inference_type='full'):
        if self.estimator is None:
            raise RuntimeError("SAM 3D Body model not loaded. Call load_model() first.")
        
        output = self.estimator.process_one_image(image_path_or_array, bboxes=bboxes, masks=masks, cam_int=cam_int, use_mask=use_mask, inference_type=inference_type)
        
        if not output or len(output) == 0:
            return {'vertices': None, 'joints': None, 'faces': self.face, 'camera': None, 'pose': None}
        
        first_output = output[0] if isinstance(output, list) else output
        
        result = {
            'vertices': first_output.get('pred_vertices'),
            'joints': first_output.get('pred_keypoints_3d') or first_output.get('pred_joint_coords'),
            'faces': self.face,
            'camera': first_output.get('focal_length'),
            'pose': first_output.get('pred_pose_raw') or first_output.get('body_pose_params'),
            'bbox': first_output.get('bbox'),
            'keypoints_2d': first_output.get('pred_keypoints_2d'),
            'global_rot': first_output.get('global_rot'),
            'shape_params': first_output.get('shape_params'),
            'hand_pose': first_output.get('hand_pose_params'),
            'all_results': output,
        }
        
        if result['vertices'] is not None:
            self.vertex_num = result['vertices'].shape[0]
            self.vertex_num_upsampled = self.vertex_num
        
        return result
    
    def upsample_mesh(self, vert, feat_list=None):
        return vert if feat_list is None else (vert, *feat_list)
    
    def get_arm(self, mesh_neutral_pose, skinning_weight=None):
        if mesh_neutral_pose is None or self.face is None or not PYTORCH3D_AVAILABLE:
            return (torch.zeros((mesh_neutral_pose.shape[0]), dtype=torch.bool).to(self.device),
                    torch.zeros((mesh_neutral_pose.shape[0]), dtype=torch.bool).to(self.device)) if mesh_neutral_pose is not None else (None, None)
        
        mesh = Meshes(verts=mesh_neutral_pose[None, :, :], faces=torch.LongTensor(self.face).to(self.device)[None, :, :])
        normal = mesh.verts_normals_packed().reshape(-1, 3).detach()
        if normal.shape[0] > 0:
            is_arm = (normal[:, 1] > math.cos(math.pi / 3)) | (normal[:, 1] < -math.cos(math.pi / 3))
            return is_arm & (normal[:, 1] > 0), is_arm & (normal[:, 1] <= 0)
        return (torch.zeros((mesh_neutral_pose.shape[0]), dtype=torch.bool).to(self.device),
                torch.zeros((mesh_neutral_pose.shape[0]), dtype=torch.bool).to(self.device))
    
    def forward(self, image, **kwargs):
        return self.process_image(image, **kwargs)


sam_3d = SAM3D() if SAM3D_AVAILABLE else None
