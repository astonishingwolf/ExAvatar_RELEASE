import torch
import torch.nn as nn
from torch.nn import functional as F
from typing import Union

# Import RGB2SH and SH2RGB from utils.transforms where they are defined
from utils.transforms import RGB2SH, SH2RGB
from common.nets.basetype import TensorDict
from common.nets.ops import inverse_sigmoid, trunc_exp, quaternion_multiply



class GSLayer(nn.Module):
    """W/O Activation Function"""

    def setup_functions(self):

        self.xyz_offset_activation = lambda x: (torch.sigmoid(x) - 0.5) * self.xyz_offset_max_step
        self.inverse_xyz_offset_activation = lambda x: inverse_sigmoid(x / self.xyz_offset_max_step + 0.5)

        self.scaling_activation = trunc_exp
        self.scaling_inverse_activation = torch.log

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = lambda x: torch.nn.functional.normalize(x, dim=-1, eps=1e-8)

        self.rgb_activation = torch.sigmoid
        self.inverse_rgb_activation = inverse_sigmoid

    def __init__(
        self,
        in_channels,
        use_rgb,
        n_layers=1,
        hidden_channels=128,
        clip_scaling=0.8,
        init_scaling=-5.0,
        init_density=0.1,
        sh_degree=0,
        xyz_offset=True,
        restrict_offset=True,
        xyz_offset_max_step=1.0,
        fix_opacity=False,
        fix_rotation=False,
        isotropic_gaussians=False,
        use_fine_feat=False,
        do_initialize=True
    ):
        super().__init__()

        self.clip_scaling = clip_scaling
        self.n_layers = n_layers

        self.use_rgb = use_rgb
        self.restrict_offset = restrict_offset
        self.xyz_offset = xyz_offset
        self.xyz_offset_max_step = xyz_offset_max_step  # 1.2 / 32
        self.fix_opacity = fix_opacity
        self.fix_rotation = fix_rotation
        self.isotropic_gaussians = isotropic_gaussians
        self.use_fine_feat = use_fine_feat

        self.attr_dict = {
            "sh": (sh_degree + 1) ** 2 * 3,
            "scale": 3,
            "xyz": 3,
            "opacity": None,
            "rotation": 4,
        }
        if not self.fix_opacity:
            self.attr_dict["opacity"] = 1

        self.out_layers = nn.ModuleDict()
        for key, out_ch in self.attr_dict.items():

            if out_ch is None:
                layers = [nn.Identity()]
            else:
                layers = []
                if n_layers > 1:
                    layers.append(nn.Linear(in_channels, hidden_channels))
                    layers.append(nn.GELU())
                    for i in range(n_layers - 2):
                        layers.append(nn.Linear(hidden_channels, hidden_channels))
                        layers.append(nn.GELU())
                    h_channels = hidden_channels
                else:
                    h_channels = in_channels
                if key == "sh" and use_rgb:
                    out_ch = 3
                if key == "sh":
                    sh_out_ch = out_ch
                layers.append(nn.Linear(h_channels, out_ch))
                layer = layers[-1]
            # initialize
            if do_initialize:
                if not (key == "sh" and use_rgb):
                    if key == "opacity" and self.fix_opacity:
                        pass
                    elif key == "rotation" and self.fix_rotation:
                        pass
                    else:
                        nn.init.constant_(layer.weight, 0)
                        nn.init.constant_(layer.bias, 0)
                if key == "scale":
                    nn.init.constant_(layer.bias, init_scaling)
                elif key == "rotation":
                    if not self.fix_rotation:
                        nn.init.constant_(layer.bias, 0)
                        nn.init.constant_(layer.bias[0], 1.0)
                elif key == "opacity":
                    if not self.fix_opacity:
                        nn.init.constant_(layer.bias, inverse_sigmoid(init_density))
            self.out_layers[key] = nn.Sequential(*layers)

        self.setup_functions()

    def hyper_step(self, step):
        self.clip_scaling = self.clip_scaling_pruner.get_value(step)

    def constrain_forward(self, ret, constrain_dict):

        # body scaling constrain
        # gs_attr.scaling[is_constrain_body] = gs_attr.scaling[is_constrain_body].clamp(max=0.02)  # magic number, which is used to constrain 
        # hand opacity constrain

        # force the hand's opacity to be 0.95
        # gs_attr.opacity[is_hand] = gs_attr.opacity[is_hand].clamp(min=0.95)

        # body scaling constrain
        # is_constrain_body = constrain_dict['is_constrain_body']
        is_upper_body = constrain_dict['is_upper_body']
        scaling = ret['scale'] 
        # scaling[is_constrain_body] body_constrain= scaling[is_constrain_body].clamp(max = 0.02)
        scaling[is_upper_body] = scaling[is_upper_body].clamp(max = 0.02)
        # scaling = scaling.clamp(max=0.02)
        ret['scaling'] = scaling

        return ret

    def freeze_scale(self):
        """Freeze scale parameters to prevent updates during training."""
        if 'scale' in self.out_layers:
            for param in self.out_layers['scale'].parameters():
                param.requires_grad = False
            print("Scale parameters frozen - scaling will remain constant during training.")

    def unfreeze_scale(self):
        """Unfreeze scale parameters to allow updates during training."""
        if 'scale' in self.out_layers:
            for param in self.out_layers['scale'].parameters():
                param.requires_grad = True
            print("Scale parameters unfrozen - scaling can be updated during training.")

    def presum(self, dic: TensorDict) -> TensorDict:
        dic['sh'] = dic['sh'].unsqueeze(-2)
        dic['rotation'] = self.rotation_activation(dic['rotation'])
        dic['xyz'] = self.xyz_offset_activation(dic['xyz'])
        return TensorDict.from_dict(dic)

    def forward_raw(self, x: torch.Tensor) -> TensorDict:
        dic = {k: self.out_layers[k](x) for k in self.attr_dict}
        return TensorDict.from_dict(dic)

    def unactivate(self, dic: Union[dict, TensorDict]) -> TensorDict:
        """Only unactivate scale, opacity and sh.
        """
        return TensorDict.from_dict({
            'scale_': self.scaling_inverse_activation(dic['scale']),  # [B, 1, L, 3]
            'rotation_': dic['rotation'],
            'opacity_': self.inverse_opacity_activation(dic['opacity']),  # [B, 1, L, 1]
            'sh_': self.inverse_rgb_activation(SH2RGB(dic['sh']))  # [B, 1, L, 1, 3]
        })
        
    def sum_residuals(self, raw_dics: list[TensorDict]):
        """Sum the residuals of the given dictionaries.
        Args:
            raw_dics: list of dictionaries with the same keys
        Returns:
            ret: dictionary with the summed residuals
        """
        ret = {}
        for k in ['scale', 'opacity', 'sh', 'xyz']:
            ret[k] = sum([raw_dic[k] for raw_dic in raw_dics])
        if self.fix_rotation:
            ref = raw_dics[0]['scale']
            identity = torch.tensor([1.0, 0.0, 0.0, 0.0], device=ref.device, dtype=ref.dtype)
            ret['rotation'] = identity.view(*([1] * (ref.ndim - 1)), 4).expand(*ref.shape[:-1], 4)
        else:
            ret['rotation'] = raw_dics[0]['rotation']
            for i in range(1, len(raw_dics)):
                ret['rotation'] = quaternion_multiply(ret['rotation'], raw_dics[i]['rotation'])
        return TensorDict.from_dict(ret)

    def activate(self, raw_dic: TensorDict):
        ret = {}

        for k in ['rotation', 'scale', 'opacity', 'sh', 'xyz']:
            v = raw_dic[k]

            if k == "rotation":
                if self.fix_rotation:
                    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], device=v.device, dtype=v.dtype)
                    v_ = identity.view(*([1] * (v.ndim - 1)), 4).expand_as(v)
                else:
                    # sum after each activation
                    v_ = self.rotation_activation(v)

            if k == "scale":
                # sum before activation
                v_ = self.scaling_activation(v)

                if self.clip_scaling is not None:
                    v_ = torch.clamp(v_, min=1e-5, max=self.clip_scaling)

                if self.isotropic_gaussians:
                    v_ = v_.mean(dim=-1, keepdim=True).expand_as(v_)

            if k == "opacity":

                if self.fix_opacity:
                    v_ = torch.ones_like(v)[..., 0:1]
                else:
                    # sum before activation
                    v_ = self.opacity_activation(v)

            if k == "sh":
                    v_ = RGB2SH(self.rgb_activation(v))

            if k == "xyz":
                # assume xyz is already activated
                v_ = v
                pass
        
            if torch.isnan(v_).any():
                print(f"NAN FOUND in activate {k}: {v_.shape}. preactivation {v.min():.3f}, {v.max():.3f} {v.dtype}")
                torch.save(raw_dic, 'raw_dic.pth')
                assert False

            ret[k] = v_

        return TensorDict(**ret)

    def forward(self, x):
        x = self.forward_raw(x)
        x = self.presum(x)
        return self.activate(x)
