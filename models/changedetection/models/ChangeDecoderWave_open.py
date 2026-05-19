import torch
import torch.nn as nn
import torch.nn.functional as F
from models.classification.models.vmamba import VSSM, LayerNorm2d, VSSBlock, Permute
from mamba_ssm import Mamba
from functools import partial
import pywt
import pywt.data

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0, init_bias=0):
        super(_ScaleModule, self).__init__()
        self.dims = dims
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)
        self.bias = None

    def forward(self, x):
        return torch.mul(self.weight, x)
def create_wavelet_filter(wave, in_size, out_size, type=torch.float):
    w = pywt.Wavelet(wave)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_filters = torch.stack([dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)], dim=0)
    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)

    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=type).flip(dims=[0])
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=type).flip(dims=[0])
    rec_filters = torch.stack([rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)], dim=0)
    rec_filters = rec_filters[:, None].repeat(out_size, 1, 1, 1)
    return dec_filters, rec_filters
def wavelet_transform(x, filters):
    b, c, h, w = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = F.conv2d(x, filters, stride=2, groups=c, padding=pad)
    x = x.reshape(b, c, 4, h // 2, w // 2)
    return x
def inverse_wavelet_transform(x, filters):
    b, c, _, h_half, w_half = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = x.reshape(b, c * 4, h_half, w_half)
    x = F.conv_transpose2d(x, filters, stride=2, groups=c, padding=pad)
    return x

class ChangeDecoder_S3MamWave_SaliAmbSim(nn.Module):
    def __init__(self, encoder_dims, channel_first, norm_layer, ssm_act_layer, mlp_act_layer, group_num, **kwargs):
        super(ChangeDecoder_S3MamWave_SaliAmbSim, self).__init__()

        wt_type = 'db1'
        base_channels = 128
        self.wt_levels = 1
        self.cos = nn.CosineSimilarity(dim=-1)

        # ---------------- 1. Wavelet Filters & Parameters ----------------
        levels_map = [('4', -1), ('3', -2), ('2', -3), ('1', -4)]
        for level, dim_idx in levels_map:
            enc_dim = encoder_dims[dim_idx]
            
            setattr(self, f'waveb{level}', nn.Conv2d(enc_dim * 2, base_channels, kernel_size=1))
            
            wt_filter, iwt_filter = create_wavelet_filter(wt_type, base_channels, base_channels, torch.float)
            setattr(self, f'wt_filter{level}', nn.Parameter(wt_filter, requires_grad=False))
            setattr(self, f'iwt_filter{level}', nn.Parameter(iwt_filter, requires_grad=False))
            setattr(self, f'wt_function{level}', partial(wavelet_transform, filters=getattr(self, f'wt_filter{level}')))
            setattr(self, f'iwt_function{level}', partial(inverse_wavelet_transform, filters=getattr(self, f'iwt_filter{level}')))
            
            setattr(self, f'wavelet_convs{level}', nn.ModuleList([
                nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=5, padding='same', groups=base_channels * 4, bias=False)
                for _ in range(self.wt_levels)
            ]))
            setattr(self, f'wavelet_scale{level}', nn.ModuleList([
                _ScaleModule([1, base_channels * 4, 1, 1], init_scale=0.1) for _ in range(self.wt_levels)
            ]))

        # Helper functions for explicit attribute creation (Ensures exact state_dict compatibility)
        def make_channel_conv(enc_dim):
            return nn.Conv2d(kernel_size=1, in_channels=enc_dim * 2, out_channels=128)
            
        def make_mamba():
            return Mamba(d_model=128 // 32, d_state=16, d_conv=4, expand=2)
            
        def make_proj():
            return nn.Sequential(nn.GroupNorm(group_num, 128), nn.SiLU())

        def make_st_block(in_c):
            return nn.Sequential(
                nn.Conv2d(kernel_size=1, in_channels=in_c, out_channels=128),
                Permute(0, 2, 3, 1) if not channel_first else nn.Identity(),
                VSSBlock(hidden_dim=128, drop_path=0.1, norm_layer=norm_layer, channel_first=channel_first,
                         ssm_d_state=kwargs['ssm_d_state'], ssm_ratio=kwargs['ssm_ratio'],
                         ssm_dt_rank=kwargs['ssm_dt_rank'], ssm_act_layer=ssm_act_layer,
                         ssm_conv=kwargs['ssm_conv'], ssm_conv_bias=kwargs['ssm_conv_bias'],
                         ssm_drop_rate=kwargs['ssm_drop_rate'], ssm_init=kwargs['ssm_init'],
                         forward_type=kwargs['forward_type'], mlp_ratio=kwargs['mlp_ratio'], mlp_act_layer=mlp_act_layer,
                         mlp_drop_rate=kwargs['mlp_drop_rate'],
                         gmlp=kwargs['gmlp'], use_checkpoint=kwargs['use_checkpoint']),
                Permute(0, 3, 1, 2) if not channel_first else nn.Identity(),
            )

        def make_fuse_layer():
            return nn.Sequential(nn.Conv2d(kernel_size=1, in_channels=128 * 7, out_channels=128),
                                 nn.BatchNorm2d(128), nn.ReLU())

        # ---------------- 2. Explicit Component Definitions ----------------
        
        # Level 4
        self.channel_conv4 = make_channel_conv(encoder_dims[-1])
        self.channel_group_mamba_4 = make_mamba()
        self.channel_group_mamba_4_flip = make_mamba()
        self.proj4 = make_proj()
        self.proj4_flip = make_proj()
        
        self.st_block_41 = make_st_block(encoder_dims[-1] * 2)
        self.st_block_42 = make_st_block(encoder_dims[-1])
        self.st_block_43 = make_st_block(encoder_dims[-1])
        self.st_block_44 = make_st_block(encoder_dims[-1])
        self.fuse_layer_4 = make_fuse_layer()

        # Level 3
        self.channel_conv3 = make_channel_conv(encoder_dims[-2])
        self.channel_group_mamba_3 = make_mamba()
        self.channel_group_mamba_3_flip = make_mamba()
        self.proj3 = make_proj()
        self.proj3_flip = make_proj()
        
        self.st_block_31 = make_st_block(encoder_dims[-2] * 2)
        self.st_block_32 = make_st_block(encoder_dims[-2])
        self.st_block_33 = make_st_block(encoder_dims[-2])
        self.st_block_34 = make_st_block(encoder_dims[-2])
        self.fuse_layer_3 = make_fuse_layer()

        # Level 2
        self.channel_conv2 = make_channel_conv(encoder_dims[-3])
        self.channel_group_mamba_2 = make_mamba()
        self.channel_group_mamba_2_flip = make_mamba()
        self.proj2 = make_proj()
        self.proj2_flip = make_proj()
        
        self.st_block_21 = make_st_block(encoder_dims[-3] * 2)
        self.st_block_22 = make_st_block(encoder_dims[-3])
        self.st_block_23 = make_st_block(encoder_dims[-3])
        self.st_block_24 = make_st_block(encoder_dims[-3])
        self.fuse_layer_2 = make_fuse_layer()

        # Level 1
        self.channel_conv1 = make_channel_conv(encoder_dims[-4])
        self.channel_group_mamba_1 = make_mamba()
        self.channel_group_mamba_1_flip = make_mamba()
        self.proj1 = make_proj()
        self.proj1_flip = make_proj()
        
        self.st_block_11 = make_st_block(encoder_dims[-4] * 2)
        self.st_block_12 = make_st_block(encoder_dims[-4])
        self.st_block_13 = make_st_block(encoder_dims[-4])
        self.st_block_14 = make_st_block(encoder_dims[-4])
        self.fuse_layer_1 = make_fuse_layer()

        # Smooth layers (Requires ResBlock, Do not delete)
        self.smooth_layer_3 = ResBlock(in_channels=128, out_channels=128, stride=1)
        self.smooth_layer_2 = ResBlock(in_channels=128, out_channels=128, stride=1)
        self.smooth_layer_1 = ResBlock(in_channels=128, out_channels=128, stride=1)

    def _upsample_add(self, x, y):
        _, _, H, W = y.size()
        return F.interpolate(x, size=(H, W), mode='bilinear') + y

    def process_wave_level(self, pre_feat, post_feat, level):
        waveb = getattr(self, f'waveb{level}')
        wt_function = getattr(self, f'wt_function{level}')
        iwt_function = getattr(self, f'iwt_function{level}')
        wavelet_convs = getattr(self, f'wavelet_convs{level}')
        wavelet_scale = getattr(self, f'wavelet_scale{level}')

        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []
        curr_x_ll = waveb(torch.cat([pre_feat, post_feat], dim=1))

        for i in range(self.wt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)
            if (curr_shape[2] % 2 > 0) or (curr_shape[3] % 2 > 0):
                curr_pads = (0, curr_shape[3] % 2, 0, curr_shape[2] % 2)
                curr_x_ll = F.pad(curr_x_ll, curr_pads)

            curr_x = wt_function(curr_x_ll)
            curr_x_ll = curr_x[:, :, 0, :, :]

            shape_x = curr_x.shape
            curr_x_tag = curr_x.reshape(shape_x[0], shape_x[1] * 4, shape_x[3], shape_x[4])
            curr_x_tag = wavelet_scale[i](wavelet_convs[i](curr_x_tag))
            curr_x_tag = curr_x_tag.reshape(shape_x)

            x_ll_in_levels.append(curr_x_tag[:, :, 0, :, :])
            x_h_in_levels.append(curr_x_tag[:, :, 1:4, :, :])

        next_x_ll = 0
        for i in range(self.wt_levels - 1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop()
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop()

            curr_x_ll = curr_x_ll + next_x_ll
            curr_x = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            next_x_ll = iwt_function(curr_x)
            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]

        return next_x_ll

    def _process_channel_group(self, pre_feat, post_feat, level):
        channel_conv = getattr(self, f'channel_conv{level}')
        mamba = getattr(self, f'channel_group_mamba_{level}')
        mamba_flip = getattr(self, f'channel_group_mamba_{level}_flip')
        proj = getattr(self, f'proj{level}')
        proj_flip = getattr(self, f'proj{level}_flip')

        cat = torch.cat((pre_feat, post_feat), dim=1)
        cat_c = channel_conv(cat)
        b, c, h, w = cat_c.size()
        
        cat_c_1 = cat_c.view(b * h * w, c)
        
        cat_flip = torch.flip(cat_c_1, (-1,))
        cat_flip_fla = cat_flip.view(b * h * w, 32, c // 32)
        cat_flip_fla = mamba_flip(cat_flip_fla)
        cat_flip_rec = cat_flip_fla.view(b, h, w, c).flip((-1,))
        cat_flip_rec = cat_flip_rec.permute(0, 3, 1, 2).contiguous()

        cat_fla = cat_c_1.view(b * h * w, 32, c // 32)
        cat_fla = mamba(cat_fla)
        cat_rec = cat_fla.view(b, h, w, c)
        cat_rec = cat_rec.permute(0, 3, 1, 2).contiguous()

        cat_rec = proj(cat_rec)
        cat_flip_rec = proj_flip(cat_flip_rec)

        cat_add_1 = cat_rec + cat_c
        cat_add_2 = cat_flip_rec + cat_c

        return cat_add_1, cat_add_2

    def _process_stage(self, pre_feat, post_feat, x_tag, cat_add_1, cat_add_2, level, prev_p=None):
        st_block_1 = getattr(self, f'st_block_{level}1')
        st_block_2 = getattr(self, f'st_block_{level}2')
        st_block_3 = getattr(self, f'st_block_{level}3')
        st_block_4 = getattr(self, f'st_block_{level}4')
        fuse_layer = getattr(self, f'fuse_layer_{level}')

        p1 = st_block_1(torch.cat([pre_feat, post_feat], dim=1))
        p1_new = p1 + x_tag

        p2 = st_block_2(torch.abs(pre_feat - post_feat))

        B, C, H, W = pre_feat.size()
        ct_tensor = torch.empty(B, C, H, 2 * W).cuda()
        t1 = pre_feat.contiguous().view(B, -1, C)
        t2 = post_feat.contiguous().view(B, -1, C)
        similarity = self.cos(t1, t2).unsqueeze(dim=-1)
        sim1 = torch.mul(t1, similarity).permute(0, 2, 1).contiguous().view(B, -1, H, W) + pre_feat
        sim2 = torch.mul(t2, similarity).permute(0, 2, 1).contiguous().view(B, -1, H, W) + post_feat
        ct_tensor[:, :, :, ::2] = sim1
        ct_tensor[:, :, :, 1::2] = sim2
        p3 = st_block_3(ct_tensor)

        am = torch.abs(sim1 - sim2)
        p4 = st_block_4(am)

        p = fuse_layer(torch.cat([p1_new, p2, p3[:, :, :, ::2], p3[:, :, :, 1::2], p4, cat_add_1, cat_add_2], dim=1))

        if prev_p is not None:
            p = self._upsample_add(prev_p, p)
            if level == '3':
                p = self.smooth_layer_2(p)
            elif level == '2':
                p = self.smooth_layer_2(p) 
            elif level == '1':
                p = self.smooth_layer_1(p)

        return p

    def forward(self, pre_features, post_features):
        pre_feat_1, pre_feat_2, pre_feat_3, pre_feat_4 = pre_features
        post_feat_1, post_feat_2, post_feat_3, post_feat_4 = post_features

        x_tag4 = self.process_wave_level(pre_feat_4, post_feat_4, '4')
        x_tag3 = self.process_wave_level(pre_feat_3, post_feat_3, '3')
        x_tag2 = self.process_wave_level(pre_feat_2, post_feat_2, '2')
        x_tag1 = self.process_wave_level(pre_feat_1, post_feat_1, '1')

        cat_4_add_1, cat_4_add_2 = self._process_channel_group(pre_feat_4, post_feat_4, '4')
        cat_3_add_1, cat_3_add_2 = self._process_channel_group(pre_feat_3, post_feat_3, '3')
        cat_2_add_1, cat_2_add_2 = self._process_channel_group(pre_feat_2, post_feat_2, '2')
        cat_1_add_1, cat_1_add_2 = self._process_channel_group(pre_feat_1, post_feat_1, '1')

        p4 = self._process_stage(pre_feat_4, post_feat_4, x_tag4, cat_4_add_1, cat_4_add_2, '4')
        p3 = self._process_stage(pre_feat_3, post_feat_3, x_tag3, cat_3_add_1, cat_3_add_2, '3', prev_p=p4)
        p2 = self._process_stage(pre_feat_2, post_feat_2, x_tag2, cat_2_add_1, cat_2_add_2, '2', prev_p=p3)
        p1 = self._process_stage(pre_feat_1, post_feat_1, x_tag1, cat_1_add_1, cat_1_add_2, '1', prev_p=p2)

        return p1