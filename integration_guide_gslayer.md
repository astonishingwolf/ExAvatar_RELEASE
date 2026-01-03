# Integration Guide: GSLayer with Existing Triplane

This guide shows how to integrate the GSLayer decoder with your existing triplane-based HumanGaussianSAM model.

## Overview

The GSLayer replaces the separate decoder networks (`geo_net`, `mean_offset_net`, `scale_net`, `rgb_net`, etc.) with a unified decoder that outputs all Gaussian parameters at once.

## Key Changes Needed

### 1. Modify `__init__` method

Replace the individual decoder networks with GSLayer:

```python
# OLD (lines 257-274):
self.geo_net = make_linear_layers([cfg.triplane_shape[0]*3, 128, 128, 128], use_gn=True)
self.mean_offset_net = make_linear_layers([128, 3], relu_final=False)
self.scale_net = make_linear_layers([128, 1], relu_final=False)
# ... etc

# NEW: Use GSLayer
from lib.gaussian_splatting import GSLayer  # Adjust import path as needed

self.gs_decoder = GSLayer(
    in_channels=cfg.triplane_shape[0]*3,  # Input: triplane features (32*3 = 96)
    use_rgb=True,  # Output RGB directly instead of SH
    n_layers=3,  # Number of MLP layers
    hidden_channels=128,
    clip_scaling=0.2,  # Max scale value
    init_scaling=-5.0,  # Initial log-scale (matches your -5.0 initialization)
    init_density=0.1,  # Initial opacity
    sh_degree=0,  # Not used if use_rgb=True
    xyz_offset=True,  # Output position offsets
    restrict_offset=True,
    xyz_offset_max_step=1.0,  # Max offset step
    fix_opacity=False,
    fix_rotation=True,  # You currently use identity rotation
    isotropic_gaussians=False,
    use_fine_feat=False,
    do_initialize=True
)
```

### 2. Modify `forward` method

Replace the decoder forward pass (lines 513-549) with GSLayer:

```python
# Extract triplane features (unchanged)
tri_feat = self.extract_tri_feature().to(device)  # Shape: (vertex_num, 96)

# Use GSLayer to decode all parameters at once
gs_output = self.gs_decoder(tri_feat)  # Returns TensorDict with keys: xyz, scale, rotation, opacity, sh/rgb

# Extract outputs
mean_offset = gs_output['xyz'].reshape(-1, 3)  # Position offsets (was mean_offset)
scale = gs_output['scale']  # Already activated (exp applied)
opacity = gs_output['opacity']  # Already activated (sigmoid applied)
rotation = gs_output['rotation']  # Quaternion (already normalized)
rgb = gs_output['sh'] if not self.gs_decoder.use_rgb else gs_output.get('rgb', gs_output['sh'])  # RGB or SH

# Convert to your expected format
if self.gs_decoder.use_rgb:
    # If GSLayer outputs RGB directly
    rgb = rgb.reshape(-1, 3)  # Shape: (vertex_num, 3)
else:
    # If using SH, convert to RGB (you may need to adapt this)
    rgb = rgb  # Handle SH conversion if needed

# Apply offsets to mesh (unchanged)
mean_3d = (mesh_posed + mean_offset).reshape(-1, 3)

# Apply transformations (unchanged)
trans_key = 'pred_cam_t' if 'pred_cam_t' in sam3d_param else 'trans'
trans = self._extract_param(sam3d_param, trans_key, (1, 3), device)
if trans.dim() == 2 and trans.shape[0] > 0:
    trans = trans[0]
mean_3d = mean_3d + trans

# Transform to camera coordinates (unchanged)
if not is_world_coord:
    R = cam_param['R'].to(device)
    t = cam_param['t'].to(device)
    # ... camera transform code unchanged ...

# Ensure scale is 3D (GSLayer outputs 3D by default if not isotropic)
if scale.shape[-1] == 1:
    scale = scale.repeat(1, 3)
elif scale.shape[-1] != 3:
    scale = scale.repeat(1, 3)

# Ensure opacity is correct shape
if opacity.dim() == 1:
    opacity = opacity.unsqueeze(-1)
elif opacity.shape[-1] != 1:
    opacity = opacity[..., 0:1]

# Return in expected format
return (
    {'mean_3d': mean_3d, 'opacity': opacity, 'scale': scale, 'rotation': rotation, 'rgb': rgb},
    {'mean_3d': mean_3d, 'opacity': opacity, 'scale': scale, 'rotation': rotation, 'rgb': rgb},  # Single output for now
    {},  # No offsets dict needed
    mesh_posed
)
```

### 3. Update `get_optimizable_params` method

Replace the decoder network parameters with GSLayer parameters:

```python
def get_optimizable_params(self):
    return [
        {'params': [self.triplane], 'name': 'triplane_human', 'lr': cfg.lr},
        {'params': list(self.gs_decoder.parameters()), 'name': 'gs_decoder_human', 'lr': cfg.lr},
        {'params': [self.shape_param], 'name': 'shape_param_human', 'lr': cfg.lr},
    ]
```

### 4. Handle Pose-Dependent Refinement (Optional)

If you want to keep the two-stage refinement (base + pose-dependent):

```python
# Base decoder (pose-independent)
self.gs_decoder_base = GSLayer(...)

# Refined decoder (pose-dependent) - takes triplane + pose features
self.gs_decoder_refined = GSLayer(
    in_channels=cfg.triplane_shape[0]*3 + self.body_pose_dim + 3,  # triplane + pose + normal
    ...
)

# In forward:
# Base prediction
gs_base = self.gs_decoder_base(tri_feat)
mean_3d_base = mesh_posed + gs_base['xyz'].reshape(-1, 3)

# Refined prediction
pose_encoding = ...  # Compute pose encoding
normal = ...  # Compute normals
feat_refined = torch.cat([tri_feat, pose_encoding, normal], dim=1)
gs_refined = self.gs_decoder_refined(feat_refined)

# Combine (GSLayer supports residual addition via sum_residuals)
gs_combined = self.gs_decoder_refined.sum_residuals([gs_base, gs_refined])
```

## Important Notes

1. **Output Format**: GSLayer outputs activated values (scales are exp'd, opacity is sigmoid'd, rotation is normalized). Your current code expects raw log-scales, so check if you need to adapt.

2. **Position Offsets**: GSLayer outputs `xyz` which are offsets, matching your `mean_offset`. The final `mean_3d = mesh_posed + offset` is correct.

3. **RGB vs SH**: If `use_rgb=True`, GSLayer outputs RGB directly. If `False`, it outputs SH coefficients. Your current code uses RGB, so set `use_rgb=True`.

4. **Rotation**: Your current code uses identity rotation. GSLayer supports `fix_rotation=True` to always output identity.

5. **Scale Initialization**: GSLayer's `init_scaling=-5.0` matches your current initialization, producing scales around `exp(-5) ≈ 0.007`.

6. **Import Paths**: Adjust the import path for GSLayer based on where your `lib` module is located.

## Training Setup

Once integrated, training works the same way:

```python
# In your training loop
model = HumanGaussianSAM(avg_shape_param=avg_shape_param)
optimizer = torch.optim.Adam(model.get_optimizable_params(), lr=cfg.lr)

# Forward pass
output = model(sam3d_param, cam_param)
gaussian_params = output[0]  # Base prediction
render_result = renderer(gaussian_params, ...)
loss = compute_loss(render_result, target_image)
loss.backward()
optimizer.step()
```

## Migration Checklist

- [ ] Add GSLayer import
- [ ] Replace decoder networks in `__init__`
- [ ] Update `forward` method to use GSLayer
- [ ] Update `get_optimizable_params`
- [ ] Test output format matches expected format
- [ ] Verify RGB/opacity/scale ranges are correct
- [ ] Update any code that expects offset dictionaries
- [ ] Test training loop with new decoder


