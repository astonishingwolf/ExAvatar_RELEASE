import os
import warnings
from typing import Optional, Dict

import torch
import torch.nn.functional as F
from einops import rearrange
import roma

MOMENTUM_ENABLED = os.environ.get("MOMENTUM_ENABLED") is None
try:
    if MOMENTUM_ENABLED:
        from mhr.mhr import MHR
        MOMENTUM_ENABLED = True
    else:
        raise ImportError
except Exception:
    MOMENTUM_ENABLED = False
    MHR = object


class GaussianParameters(dict):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.__dict__ = self


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(torch.clamp(x[positive_mask], min=1e-8))
    return ret


def standardize_quaternion(quaternions: torch.Tensor) -> torch.Tensor:
    return torch.where(quaternions[..., 0:1] < 0, -quaternions, quaternions)


def quaternion_raw_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = torch.unbind(a, -1)
    bw, bx, by, bz = torch.unbind(b, -1)
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    return torch.stack((ow, ox, oy, oz), -1)


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )

    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))

    return quat_candidates[
        F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :
    ].reshape(batch_dim + (4,))


def quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ab = quaternion_raw_multiply(a, b)
    return standardize_quaternion(ab)


def _trs_to_matrix(trs: torch.Tensor, to_meters: bool = True) -> torch.Tensor:
    t = trs[..., :3]
    if to_meters:
        t = t / 100.0
    q = trs[..., 3:7]
    s = trs[..., 7:8]
    rot = roma.unitquat_to_rotmat(q)
    rot_scaled = rot * s.unsqueeze(-1)

    mat = torch.zeros(*trs.shape[:-1], 4, 4, device=trs.device, dtype=trs.dtype)
    mat[..., :3, :3] = rot_scaled
    mat[..., :3, 3] = t
    mat[..., 3, 3] = 1.0
    return mat



class MHRAnimatableGaussians:
    """
    Animatable 3D Gaussians driven by the Meta Human Rig (MHR) model.

    This class uses the MHR class directly from the momentum package.

    Key Features:
    -   **Backend:** Uses MHR class from mhr.mhr module
    -   **LOD Support:** Configurable level of detail (0-6, where 0 is highest detail)
    -   **Animation:** Accepts shape, model (pose), and expression parameters
    -   **Gaussian Anchoring:** Manages 3D Gaussians anchored to MHR mesh vertices

    Workflow:
    1.  Initialize with desired LOD
    2.  `set_animate_params()`: Feed shape/model/expression params
    3.  `animate_gaussians()`: Transform T-pose Gaussians to world space
    """

    def __init__(
        self,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        lod: int = 1,
        mhr_model: Optional[MHR] = None,
        mhr_model_path: Optional[str] = None,
    ):
        """
        Args:
            device: torch device.
            lod: Level of detail for MHR model (0-6). Default is 1 (matches TScript behavior).
            mhr_model: Optional pre-loaded MHR model instance.
            mhr_model_path: Optional path to MHR assets folder or torchscript model (.pt).
        """
        self.device = device
        self.lod = lod

        # Load MHR model
        if mhr_model is not None:
            self.mhr = mhr_model.to(device)
        elif lod == 1 or not MOMENTUM_ENABLED:
            if mhr_model_path is not None and os.path.exists(mhr_model_path):
                self.mhr = torch.jit.load(mhr_model_path, map_location=device)
            else:
                if MOMENTUM_ENABLED:
                    self.mhr = MHR.from_files(device=device, lod=lod)
                else:
                    raise ValueError(f"MHR model path {mhr_model_path} does not exist and pymomentum is not available.")
        else:
            self.mhr = MHR.from_files(device=device, lod=lod)

        self.mhr.eval()
        for param in self.mhr.parameters():
            param.requires_grad = False

        # Blendshape counts (torchscript models may omit expression blendshapes)
        self.num_identity_blendshapes, self.num_expr_blendshapes = self._get_blendshape_counts()

        # Static buffers from MHR
        ct = self.mhr.character_torch
        self.rest_vertices = ct.mesh.rest_vertices.to(device) / 100.0  # meters
        self.faces = ct.mesh.faces.long()
        self.inverse_bind_pose = ct.linear_blend_skinning.inverse_bind_pose.to(device)
        self.skin_indices_flattened = ct.linear_blend_skinning.skin_indices_flattened.to(device).long()
        self.skin_weights_flattened = ct.linear_blend_skinning.skin_weights_flattened.to(device)
        self.vert_indices_flattened = ct.linear_blend_skinning.vert_indices_flattened.to(device).long()
        self.joint_parents = ct.skeleton.joint_parents.to(device).long()

        self.num_joints = self.inverse_bind_pose.shape[0]
        self.num_verts = self.rest_vertices.shape[0]

        # Animation state
        self.offset_xyz = torch.zeros((1, 1, self.num_verts, 3), device=device)
        self.scale = torch.ones((1, 1, self.num_verts, 3), device=device)
        self.rotation = torch.tensor([1, 0, 0, 0], device=device, dtype=torch.float32)[None, None, None, :].repeat(1, 1, self.num_verts, 1)
        self.opacity = torch.ones((1, 1, self.num_verts, 1), device=device)
        self.sh = torch.zeros((1, 1, self.num_verts, 1, 3), device=device)

        self.shape_params = None
        self.model_params = None
        self.expr_params = None
        self.apply_pose_correctives = True

        rest_pose = self._compute_rest_pose(
            torch.zeros(1, self.num_identity_blendshapes, device=device)
        )
        # Store as [V, 3] to match downstream anchor-point expectations.
        self.query_points = rest_pose[0] if rest_pose.ndim == 3 else rest_pose

    def to(self, device):
        """Move buffers and model to device."""
        self.device = device
        self.mhr = self.mhr.to(device)
        for attr in ["rest_vertices", "inverse_bind_pose", "skin_indices_flattened",
                     "skin_weights_flattened", "vert_indices_flattened", "joint_parents",
                     "offset_xyz", "scale", "rotation", "opacity", "sh", "query_points"]:
            setattr(self, attr, getattr(self, attr).to(device))
        return self

    # ----------- Core MHR helpers -----------
    def _compute_joint_parameters(self, model_params: torch.Tensor) -> torch.Tensor:
        """
        model_params: [B, 204]
        identity: [B, 45] (unused, kept for API compatibility)
        returns: joint_parameters [B, J, 8] from parameter transform
        """

        padding = torch.zeros(model_params.shape[0], self.num_identity_blendshapes).to(model_params).requires_grad_(False)
        joint_parameters = torch.cat([model_params, padding], dim=1)
        return self.mhr.character_torch.model_parameters_to_joint_parameters(joint_parameters)

    def _compute_rest_pose(self, identity: torch.Tensor) -> torch.Tensor:
        """
        Returns rest pose vertices after blendshapes (before pose correctives), in meters.

        Args:
            identity: [B, 45] identity blendshape coefficients
            expr: [B, 72] face expression coefficients
        """
        # Ensure identity and expr have compatible batch dimensions
        if identity.ndim == 1:
            identity = identity.unsqueeze(0)

        rest_pose = self.mhr.character_torch.blend_shape.forward(identity)
        return rest_pose / 100.0  # Convert from cm to meters

    def _apply_pose_correctives(self, joint_parameters: torch.Tensor, rest_pose: torch.Tensor) -> torch.Tensor:
        if self.apply_pose_correctives and self.mhr.pose_correctives_model is not None:
            corr = self.mhr.pose_correctives_model(joint_parameters)
            rest_pose = rest_pose + corr / 100.0  # corr is in cm
        return rest_pose

    def _compute_skeleton_state(self, joint_parameters: torch.Tensor) -> torch.Tensor:
        return self.mhr.character_torch.joint_parameters_to_skeleton_state(joint_parameters)

    def _blend_transforms(self, joint_mats: torch.Tensor) -> torch.Tensor:
        """
        joint_mats: [BN, J, 4, 4]
        returns per-vertex transform matrices [BN, V, 4, 4]
        """
        ibp = _trs_to_matrix(self.inverse_bind_pose, to_meters=True)  # [J,4,4]
        comp = torch.matmul(joint_mats.index_select(1, self.skin_indices_flattened), ibp.index_select(0, self.skin_indices_flattened))
        weights = self.skin_weights_flattened.view(1, -1, 1, 1)
        comp = comp * weights  # [BN, K, 4, 4]
        per_vertex = torch.zeros(joint_mats.shape[0], self.num_verts, 4, 4, device=joint_mats.device, dtype=joint_mats.dtype)
        per_vertex.index_add_(1, self.vert_indices_flattened, comp)
        return per_vertex

    # ----------- Public API -----------
    def set_animate_params(
        self,
        shape_params: torch.Tensor,
        model_params: torch.Tensor,
        expr_params: Optional[torch.Tensor] = None,
        apply_pose_correctives: bool = True,
    ):
        """
        Store animation parameters.
        Args:
            shape_params: [B, 45]
            model_params: [B, N, 204] or [B, 204]
            expr_params: [B, N, 72] or None (defaults to zeros)
        """
        if model_params.ndim == 2:
            model_params = model_params[:, None, :]
            if expr_params is not None and expr_params.ndim == 2:
                expr_params = expr_params[:, None, :]

        B, N, _ = model_params.shape
        if expr_params is None:
            expr_params = torch.zeros(B, N, self.num_expr_blendshapes, device=model_params.device)
        else:
            expected_expr = self.num_expr_blendshapes
            if expected_expr == 0:
                expr_params = expr_params[..., :0]
            elif expr_params.shape[-1] != expected_expr:
                if expr_params.shape[-1] > expected_expr:
                    expr_params = expr_params[..., :expected_expr]
                else:
                    pad = expected_expr - expr_params.shape[-1]
                    expr_params = F.pad(expr_params, (0, pad))
        self.shape_params = shape_params.to(self.device).float()
        self.model_params = model_params.to(self.device).float()
        self.expr_params = expr_params.to(self.device).float()
        self.apply_pose_correctives = apply_pose_correctives

    def _get_blendshape_counts(self) -> tuple[int, int]:
        """Infer identity/expression blendshape counts, guarding torchscript models."""
        ct = self.mhr.character_torch
        total = None
        if hasattr(ct, "blend_shape") and hasattr(ct.blend_shape, "shape_vectors"):
            try:
                total = int(ct.blend_shape.shape_vectors.shape[0])
            except Exception:
                total = None

        identity = None
        expr = None
        if hasattr(self.mhr, "get_num_identity_blendshapes"):
            try:
                identity = int(self.mhr.get_num_identity_blendshapes())
            except Exception:
                identity = None
        if hasattr(self.mhr, "get_num_face_expression_blendshapes"):
            try:
                expr = int(self.mhr.get_num_face_expression_blendshapes())
            except Exception:
                expr = None

        if identity is None and total is not None:
            identity = total
        if expr is None:
            expr = 0

        return identity or 0, expr or 0

    def _prepare_pose(self, pose_indices):
        assert self.shape_params is not None, "Call set_animate_params first."
        B = self.shape_params.shape[0]
        N = len(pose_indices)
        shape = self.shape_params[:, None, :].expand(B, N, -1).reshape(B * N, -1)
        model = self.model_params[:, pose_indices].reshape(B * N, -1)
        expr = self.expr_params[:, pose_indices].reshape(B * N, -1)
        return shape, model, expr, B, N

    def _compute_pose_transforms(self, shape, model, expr):
        joint_params = self._compute_joint_parameters(model)
        skel_state = self._compute_skeleton_state(joint_params)
        rest_pose = self._compute_rest_pose(shape)
        rest_pose = self._apply_pose_correctives(joint_params, rest_pose)
        joint_mats = _trs_to_matrix(skel_state, to_meters=True)  # [BN, J, 4,4]
        per_vertex_tf = self._blend_transforms(joint_mats)  # [BN, V, 4,4]
        return rest_pose, per_vertex_tf, joint_mats

    def animate_gaussians(
        self,
        tpose_gs_dic,
        pose_indices=None,
        to_colmap=True,
    ) -> GaussianParameters:
        """
        Animate T-pose Gaussians using MHR transforms.
        Args:
            tpose_gs_dic: TensorDict with keys offset_xyz, scale, rotation, opacity, sh.
                Shapes [B, 1, L, ...]; L must equal num_verts if no anchor mapping is provided.
            pose_indices: list of pose indices to animate; defaults to all.
            to_colmap: apply COLMAP coordinate flip.
        Returns:
            GaussianParameters with shapes [B, N, L, ...]
        """
        if pose_indices is None:
            pose_indices = list(range(self.model_params.shape[1]))
        shape, model, expr, B, N = self._prepare_pose(pose_indices)

        # Validate anchors
        offset_xyz = tpose_gs_dic["offset_xyz"]
        scale_in = tpose_gs_dic["scale"]
        rotation_in = tpose_gs_dic["rotation"]
        opacity_in = tpose_gs_dic["opacity"]
        sh_in = tpose_gs_dic["sh"]

        L = offset_xyz.shape[2]
        if L != self.num_verts:
            raise ValueError(f"L={L} must equal number of verts {self.num_verts}")

        rest_pose, per_vertex_tf, _ = self._compute_pose_transforms(shape, model, expr)
        per_vertex_tf = rearrange(per_vertex_tf, "(b n) ... -> b n ...", b=B, n=N)
        rest_pose = rearrange(rest_pose, "(b n) v c -> b n v c", b=B, n=N)

        # Base points are rest pose vertices
        base_points = rest_pose  # [B,N,L,3]

        # Expand T-pose GS params across poses
        offset_xyz = offset_xyz.expand(B, N, L, 3)
        scale = scale_in.expand(B, N, L, 3)
        rotation = rotation_in.expand(B, N, L, 4)
        opacity = opacity_in.expand(B, N, L, 1)
        sh = sh_in.expand(B, N, L, 1, 3)

        base_mean = base_points + offset_xyz
        base_h = torch.cat([base_mean, torch.ones_like(base_mean[..., :1])], dim=-1)[..., None]  # [B,N,L,4,1]

        # Apply transforms
        tf_selected = per_vertex_tf  # [B,N,L,4,4]
        posed_h = torch.matmul(tf_selected, base_h).squeeze(-1)
        posed_xyz = posed_h[..., :3]

        rot_mat = tf_selected[..., :3, :3]
        rigid_quat = F.normalize(matrix_to_quaternion(rot_mat).float(), dim=-1, eps=1e-5).to(rot_mat.dtype)
        posed_quat = quaternion_multiply(rigid_quat, rotation)

        gs_param = GaussianParameters(
            xyz=posed_xyz,
            scale=scale,
            rotation=posed_quat,
            opacity=opacity,
            sh=sh,
        )

        if to_colmap:
            sign = torch.tensor([1, 1, -1, -1], device=gs_param.xyz.device, dtype=gs_param.xyz.dtype)
            gs_param.xyz *= sign[1:].view(1, 1, 1, -1)
            gs_param.rotation *= sign.view(1, 1, 1, -1)
        return gs_param

    # Convenience: mimic slim_animatable_gaussians naming
    def to_gaussian_parameters(self, pose_indices=None, to_colmap=True):
        return self.animate_gaussians(
            tpose_gs_dic={
                "offset_xyz": self.offset_xyz,
                "scale": self.scale,
                "rotation": self.rotation,
                "opacity": self.opacity,
                "sh": self.sh,
            },
            pose_indices=pose_indices,
            to_colmap=to_colmap,
        )

    def state_dict(self) -> Dict[str, torch.Tensor]:
        keys = ["offset_xyz", "scale", "rotation", "opacity", "sh"]
        return {k: getattr(self, k) for k in keys}

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        for k, v in state_dict.items():
            if hasattr(self, k):
                setattr(self, k, v.to(self.device))
        return self

    def forward_mhr(
        self,
        identity_coeffs: torch.Tensor,
        model_parameters: torch.Tensor,
        face_expr_coeffs: Optional[torch.Tensor] = None,
        apply_correctives: bool = True,
    ):
        """
        Direct forward pass through MHR model.

        Args:
            identity_coeffs: [B, 45] identity blendshape coefficients
            model_parameters: [B, 204] model parameters
            face_expr_coeffs: [B, 72] face expression coefficients (optional)
            apply_correctives: whether to apply pose correctives

        Returns:
            verts: [B, V, 3] vertices in centimeters
            skel_state: [B, J, 8] skeleton state
        """
        return self.mhr(identity_coeffs, model_parameters, face_expr_coeffs, apply_correctives)
