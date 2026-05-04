""" Vision Transformer (ViT) in PyTorch

A PyTorch implement of Vision Transformers as described in:

'An Image Is Worth 16 x 16 Words: Transformers for Image Recognition at Scale'
    - https://arxiv.org/abs/2010.11929

`How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers`
    - https://arxiv.org/abs/2106.10270

The official jax code is released and available at https://github.com/google-research/vision_transformer

DeiT model defs and weights from https://github.com/facebookresearch/deit,
paper `DeiT: Data-efficient Image Transformers` - https://arxiv.org/abs/2012.12877

Acknowledgments:
* The paper authors for releasing code and weights, thanks!
* I fixed my class token impl based on Phil Wang's https://github.com/lucidrains/vit-pytorch ... check it out
for some einops/einsum fun
* Simple transformer style inspired by Andrej Karpathy's https://github.com/karpathy/minGPT
* Bert reference code checks against Huggingface Transformers and Tensorflow Bert

Hacked together by / Copyright 2020, Ross Wightman
"""
import logging
import math
import warnings
from collections import OrderedDict
from functools import partial

import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD

sys.path.append(f"{os.getenv('DOMAINBED_PROJECT_DIR')}/domainbed")

from vit_helpers import build_model_with_cfg, named_apply, adapt_input_conv
from timm.models.layers import PatchEmbed, Mlp, DropPath, trunc_normal_, lecun_normal_
from timm.models.registry import register_model

# Suppress duplicate timm registration warnings caused by local model definitions
# reusing canonical timm model names.
warnings.filterwarnings(
    'ignore',
    message=r'Overwriting .* in registry with domainbed\.vision_transformer\..*',
    category=UserWarning,
)

if float(torch.version.cuda) > 10.1:
    # tutel only works above cuda 10.1
    from tutel import moe as tutel_moe

_logger = logging.getLogger(__name__)


def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 1000, 'input_size': (3, 224, 224), 'pool_size': None,
        'crop_pct': .9, 'interpolation': 'bicubic', 'fixed_input_size': True,
        'mean': IMAGENET_INCEPTION_MEAN, 'std': IMAGENET_INCEPTION_STD,
        'first_conv': 'patch_embed.proj', 'classifier': 'head',
        **kwargs
    }


default_cfgs = {
    # patch models (weights from official Google JAX impl)
    # PyTorch weights on Hugging Face (not JAX .npz): hub id is merged in
    # vit_helpers.build_model_with_cfg (PRETRAINED_HF_HUB_BY_VARIANT) so timm PretrainedCfg
    # never sees the `hf_hub` key. Same weights as timm vit_tiny_patch16_224.augreg_in21k.
    'vit_tiny_patch16_224': _cfg(
        url='',
        num_classes=21843),
    'vit_tiny_patch16_384': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'Ti_16-i21k-300ep-lr_0.001-aug_none-wd_0.03-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.03-res_384.npz',
        input_size=(3, 384, 384), crop_pct=1.0),
    'vit_small_patch32_224': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'S_32-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.03-res_224.npz'),
    'vit_small_patch32_384': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'S_32-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.03-res_384.npz',
        input_size=(3, 384, 384), crop_pct=1.0),
    # PyTorch checkpoints (not JAX .npz): MoE models need vit_helpers to map
    # dense fc1/fc2 → tutel batched_fc*_w.  JAX _load_weights() cannot copy into
    # tutel experts and logs "Skipping expert weight copy" → random MoE, ~chance accuracy.
    # This definition matches the DeiT small variant (see model docstring below).
    'vit_small_patch16_224': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'S_16-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.03-res_224.npz'),
    'vit_small_patch16_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/'
            'jx_vit_small_p16_384-21bdb668.pth',
        input_size=(3, 384, 384), crop_pct=1.0),
    'vit_base_patch32_224': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'B_32-i21k-300ep-lr_0.001-aug_medium1-wd_0.03-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.03-res_224.npz'),
    'vit_base_patch32_384': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'B_32-i21k-300ep-lr_0.001-aug_light1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.03-res_384.npz',
        input_size=(3, 384, 384), crop_pct=1.0),
    'vit_base_patch16_224': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.npz'),
    'vit_clip_base_patch16_224': _cfg(
        url='https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt'),
    'vit_clip_large_patch16_224': _cfg(
        url='https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt'),
    'vit_base_patch16_384': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_384.npz',
        input_size=(3, 384, 384), crop_pct=1.0),
    'vit_base_patch8_224': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'B_8-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0--imagenet2012-steps_20k-lr_0.01-res_224.npz'),
    'vit_large_patch32_224': _cfg(
        url='',  # no official model weights for this combo, only for in21k
    ),
    'vit_large_patch32_384': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_p32_384-9b920ba8.pth',
        input_size=(3, 384, 384), crop_pct=1.0),
    'vit_large_patch16_224': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'L_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.1-sd_0.1--imagenet2012-steps_20k-lr_0.01-res_224.npz'),
    'vit_large_patch16_384': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/'
            'L_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.1-sd_0.1--imagenet2012-steps_20k-lr_0.01-res_384.npz',
        input_size=(3, 384, 384), crop_pct=1.0),

    'vit_huge_patch14_224': _cfg(url=''),
    'vit_giant_patch14_224': _cfg(url=''),
    'vit_gigantic_patch14_224': _cfg(url=''),

    # patch models, imagenet21k (weights from official Google JAX impl)
    'vit_tiny_patch16_224_in21k': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/Ti_16-i21k-300ep-lr_0.001-aug_none-wd_0.03-do_0.0-sd_0.0.npz',
        num_classes=21843),
    'vit_small_patch32_224_in21k': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/S_32-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0.npz',
        num_classes=21843),
    'vit_small_patch16_224_in21k': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/S_16-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0.npz',
        num_classes=21843),
    'vit_base_patch32_224_in21k': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/B_32-i21k-300ep-lr_0.001-aug_medium1-wd_0.03-do_0.0-sd_0.0.npz',
        num_classes=21843),
    'vit_base_patch16_224_in21k': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz',
        num_classes=21843),
    'vit_base_patch8_224_in21k': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/B_8-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz',
        num_classes=21843),
    'vit_large_patch32_224_in21k': _cfg(
        url='https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_large_patch32_224_in21k-9046d2e7.pth',
        num_classes=21843),
    'vit_large_patch16_224_in21k': _cfg(
        url='https://storage.googleapis.com/vit_models/augreg/L_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.1-sd_0.1.npz',
        num_classes=21843),
    'vit_huge_patch14_224_in21k': _cfg(
        url='https://storage.googleapis.com/vit_models/imagenet21k/ViT-H_14.npz',
        num_classes=21843),

    # SAM trained models (https://arxiv.org/abs/2106.01548)
    'vit_base_patch32_sam_224': _cfg(
        url='https://storage.googleapis.com/vit_models/sam/ViT-B_32.npz'),
    'vit_base_patch16_sam_224': _cfg(
        url='https://storage.googleapis.com/vit_models/sam/ViT-B_16.npz'),

    # deit models (FB weights)
    'deit_tiny_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    'deit_tiny_patch32_224': _cfg(
        url='',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    'deit_small_patch32_224': _cfg(
        url='',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    'deit_small_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    # Custom depth-8 DeiT-small variant (no official FB URL; intended for custom ckpts)
    'deit_small_patch16_224_depth8': _cfg(
        url='',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    'deit_base_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    'deit_base_patch16_384': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_patch16_384-8de9b5d1.pth',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD, input_size=(3, 384, 384), crop_pct=1.0),
    'deit_tiny_distilled_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_tiny_distilled_patch16_224-b40b3cf7.pth',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD, classifier=('head', 'head_dist')),
    'deit_small_distilled_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_small_distilled_patch16_224-649709d9.pth',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD, classifier=('head', 'head_dist')),
    'deit_base_distilled_patch16_224': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_distilled_patch16_224-df68dfff.pth',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD, classifier=('head', 'head_dist')),
    'deit_base_distilled_patch16_384': _cfg(
        url='https://dl.fbaipublicfiles.com/deit/deit_base_distilled_patch16_384-d0272ac0.pth',
        mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD, input_size=(3, 384, 384), crop_pct=1.0,
        classifier=('head', 'head_dist')),

    # ViT ImageNet-21K-P pretraining by MILL
    'vit_base_patch16_224_miil_in21k': _cfg(
        url='https://miil-public-eu.oss-eu-central-1.aliyuncs.com/model-zoo/ImageNet_21K_P/models/timm/vit_base_patch16_224_in21k_miil.pth',
        mean=(0, 0, 0), std=(1, 1, 1), crop_pct=0.875, interpolation='bilinear', num_classes=11221,
    ),
    'vit_base_patch16_224_miil': _cfg(
        url='https://miil-public-eu.oss-eu-central-1.aliyuncs.com/model-zoo/ImageNet_21K_P/models/timm'
            '/vit_base_patch16_224_1k_miil_84_4.pth',
        mean=(0, 0, 0), std=(1, 1, 1), crop_pct=0.875, interpolation='bilinear',
    ),
    # Relative-position ViT-Small (timm vit_relpos_small_patch16_224.sw_in1k).
    # Same dims as DeiT-small (embed=384, heads=6, depth=12, mlp_ratio=4).
    # Hub id in PRETRAINED_HF_HUB_BY_VARIANT (vit_helpers.py) — not here to
    # avoid PretrainedCfg(**) rejection on older timm versions.
    # relpos-specific tensors (rel biases, pos_embed) are dropped by
    # relpos_to_standard_vit_filter; our absolute pos_embed is reinitialised fresh.
    'vit_relpos_small_patch16_224': _cfg(url='', num_classes=1000),
}

# HF hub ids for some variants live in vit_helpers.PRETRAINED_HF_HUB_BY_VARIANT (merged at
# build time) because timm PretrainedCfg(**default_cfgs[name]) rejects a literal `hf_hub` key.


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, return_attention=False):
        if return_attention:
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            x = self.proj(x)
            x = self.proj_drop(x)
            return x, attn
        else:
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            x = self.proj(x)
            x = self.proj_drop(x)
            return x


class DeepExpertMoE(nn.Module):
    """
    Mixture-of-Experts with configurable per-expert FFN depth.

    Tutel's built-in 'ffn' expert always has exactly 1 hidden layer:
        Linear(D, H) → GELU → Linear(H, D)

    This module supports N hidden layers per expert:
        Linear(D, H) → GELU → [Linear(H, H) → GELU] × (N-1) → Linear(H, D)

    Uses cosine-similarity top-k routing with a gshard load-balancing aux loss,
    matching the behaviour of the default tutel 'cosine_top' router.
    The module exposes a `l_aux` attribute after every forward pass so it is a
    drop-in replacement for the tutel moe_layer inside Block.
    """

    def __init__(
        self,
        model_dim,
        hidden_dim,
        num_experts,
        num_hidden_layers=2,
        top_k=1,
        router_jitter_std: float = 0.0,
        expert_dropout: float = 0.0,
        router_sampling: str = 'topk',
        router_gumbel_temp: float = 1.0,
    ):
        super().__init__()
        assert num_hidden_layers >= 1, "num_hidden_layers must be >= 1"
        self.num_experts = num_experts
        self.num_global_experts = num_experts  # for parameter_count_report compat
        self.top_k = top_k
        self.router_jitter_std = float(router_jitter_std)
        self.router_sampling = str(router_sampling)
        self.router_gumbel_temp = float(router_gumbel_temp)
        self.force_uniform_routing = False
        self.l_aux = torch.tensor(0.0)
        self.router_entropy = torch.tensor(0.0)
        self.router_diversity = torch.tensor(0.0)

        # Cosine-similarity router (matches tutel's 'cosine_top')
        self.expert_centroids = nn.Parameter(torch.empty(num_experts, model_dim))
        nn.init.trunc_normal_(self.expert_centroids, std=0.02)

        # Per-expert deep MLPs stored as an nn.ModuleList so PyTorch tracks params
        self.experts = nn.ModuleList([
            self._build_expert(model_dim, hidden_dim, num_hidden_layers)
            for _ in range(num_experts)
        ])
        self.expert_dropout = nn.Dropout(float(expert_dropout)) if float(expert_dropout) > 0 else nn.Identity()

    @staticmethod
    def _build_expert(in_dim, hidden_dim, num_hidden_layers):
        """Build one expert MLP with `num_hidden_layers` hidden layers."""
        layers = [nn.Linear(in_dim, hidden_dim), nn.GELU()]
        for _ in range(num_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, in_dim))
        return nn.Sequential(*layers)

    def forward(self, x, router_query=None):
        """
        x            : [B, N, D]  token features — always used for expert computation.
        router_query : [B, N, D]  optional alternative routing signal (cross-layer context).
                       When provided the cosine scores are computed from router_query while
                       the expert MLPs still process the original x.  This separates the
                       *routing* signal (multi-depth context) from the *expert* computation
                       (current-block features only), reducing domain-specific overfitting.
        """
        # x: [B, N, D]
        B, N, D = x.shape
        x_flat = x.reshape(-1, D)  # [S, D], S = B*N

        # Cosine routing — optionally use a richer query for routing only.
        # We detach both the token features and routing query: gradients should
        # not flow *backward through the cached router input* so that each block's
        # backward pass stays independent and routing doesn't destabilise feature learning.
        rq_flat = router_query.reshape(-1, D) if router_query is not None else x_flat
        x_norm = F.normalize(rq_flat.detach(), dim=-1)
        c_norm = F.normalize(self.expert_centroids, dim=-1)
        scores = x_norm @ c_norm.T  # [S, E]
        if self.training and self.router_jitter_std > 0:
            scores = scores + torch.randn_like(scores) * self.router_jitter_std

        if self.training and self.force_uniform_routing:
            scores = torch.zeros_like(scores)

        if self.training and self.router_sampling == 'stochastic':
            probs = scores.softmax(dim=-1)
            topk_indices = torch.multinomial(
                probs,
                num_samples=min(self.top_k, self.num_experts),
                replacement=False
            )
            topk_weights = probs.gather(1, topk_indices)
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-8)
        elif self.training and self.router_sampling == 'gumbel_topk':
            u = torch.rand_like(scores).clamp_(1e-8, 1.0 - 1e-8)
            gumbel_noise = -torch.log(-torch.log(u))
            noisy_scores = scores + gumbel_noise * self.router_gumbel_temp
            topk_weights, topk_indices = noisy_scores.topk(self.top_k, dim=-1)
            topk_weights = topk_weights.softmax(dim=-1)
        else:
            topk_weights, topk_indices = scores.topk(self.top_k, dim=-1)  # [S, top_k]
            topk_weights = topk_weights.softmax(dim=-1)

        self._last_topk_indices = topk_indices.detach()

        # Gshard load-balancing aux loss: E * Σ(fraction_i * mean_prob_i)
        with torch.no_grad():
            f = torch.zeros(self.num_experts, device=x.device)
            for k in range(self.top_k):
                f.scatter_add_(0, topk_indices[:, k],
                               torch.ones(x_flat.shape[0], device=x.device))
            f = f / (x_flat.shape[0] * self.top_k)
        token_probs = scores.softmax(dim=-1)
        p = token_probs.mean(dim=0)
        self.l_aux = self.num_experts * (f * p).sum()
        self.router_entropy = -(token_probs * torch.log(token_probs + 1e-8)).sum(dim=-1).mean()
        c_norm2 = F.normalize(self.expert_centroids, dim=-1)
        c_sim = c_norm2 @ c_norm2.T
        eye = torch.eye(self.num_experts, dtype=torch.bool, device=x.device)
        self.router_diversity = c_sim.masked_fill(eye, 0.0).pow(2).mean()

        # Dispatch: each expert processes only the tokens routed to it
        out = torch.zeros_like(x_flat)
        for e_idx, expert in enumerate(self.experts):
            token_weights = torch.zeros(x_flat.shape[0], device=x.device)
            selected = torch.zeros(x_flat.shape[0], dtype=torch.bool, device=x.device)
            for k in range(self.top_k):
                mask_k = topk_indices[:, k] == e_idx
                selected |= mask_k
                token_weights[mask_k] += topk_weights[mask_k, k]
            if selected.any():
                expert_out = self.expert_dropout(expert(x_flat[selected]))
                out[selected] += expert_out * token_weights[selected, None]

        return out.view(B, N, D)


class ExpertChoiceMoE(nn.Module):
    """Expert-Choice Mixture of Experts (Zhou et al., 2022) — improved routing.

    TOKEN-CHOICE problem (cosine_top with many experts):
        Every token must rank all E experts and pick top-k.  When E is large
        (e.g. 24) many experts have similar cosine similarities → the top-k
        decision is nearly random → expert specialisation never forms.

    EXPERT-CHOICE solution:
        Flip the selection: each expert independently picks its top-K tokens
        from the sequence.  K = ceil(N × capacity_factor / E).

        Benefits
        --------
        • Perfect load balance by construction — no gShard aux-loss needed.
        • Each routing decision is a 1-of-N competition (over tokens), not a
          1-of-E competition (over experts) → far lower noise with large E.
        • Naturally handles variable sequence lengths.

    Improvements over naive linear router
    --------------------------------------
    • Cosine-similarity routing (expert_centroids): same inductive bias as
      cosine_top — tokens and centroids live on a hypersphere so affinity is
      scale-invariant and training starts with a meaningful signal immediately.
    • Learnable temperature (log_temp): controls the sharpness of the softmax
      over tokens.  Optimised end-to-end.
    • Expert diversity loss (l_aux): penalises high pairwise cosine similarity
      between experts' token-gate distributions.  Without this, all experts
      converge to the same token subset — identical to having one expert.

    Args:
        dim            : token embedding dimension
        hidden_dim     : hidden dim of each expert's 2-layer FFN
        num_experts    : number of expert FFNs
        capacity_factor: avg tokens each expert sees = capacity_factor × N / E
        drop           : dropout applied after GELU inside experts
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int,
        capacity_factor: float = 1.25,
        drop: float = 0.0,
        router_sampling: str = 'topk',
        router_gumbel_temp: float = 1.0,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_global_experts = num_experts  # compat with parameter_count_report
        self.hidden_dim = hidden_dim
        self.capacity_factor = capacity_factor
        self.router_sampling = str(router_sampling)
        self.router_gumbel_temp = float(router_gumbel_temp)
        self.force_uniform_routing = False

        # Stacked per-expert weights for vectorised einsum (no Python loop in forward)
        # w1[e]: Linear(D → H) stored as [D, H] (in, out) for einsum 'bekd,edh->bekh'
        # w2[e]: Linear(H → D) stored as [H, D] (in, out) for einsum 'bekh,ehd->bekd'
        self.w1 = nn.Parameter(torch.zeros(num_experts, dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(num_experts, hidden_dim))
        self.w2 = nn.Parameter(torch.zeros(num_experts, hidden_dim, dim))
        self.b2 = nn.Parameter(torch.zeros(num_experts, dim))

        # Cosine-similarity router: each expert has a learned prototype (centroid).
        # Using cosine similarity (like cosine_top) gives a stable routing signal
        # from the start — the ViT feature space is approximately hyperspherical.
        self.expert_centroids = nn.Parameter(torch.empty(num_experts, dim))

        # Learnable routing temperature.  Critical initialisation: with temp=1.0
        # (log_temp=0) the cosine logits span only ≈[-0.22, 0.22] for 192-dim unit
        # vectors, so softmax over 197 tokens is ≈ uniform for all experts → gates
        # are identical → diversity loss stays stuck.  Starting at 0.1 gives logit
        # range ≈[-2.2, 2.2] so each centroid picks clearly different top tokens.
        self.log_temp = nn.Parameter(torch.full((1,), math.log(0.1)))

        self.drop = nn.Dropout(drop) if drop > 0.0 else nn.Identity()
        self.l_aux = torch.tensor(0.0)
        self.router_entropy = torch.tensor(0.0)
        self.router_diversity = torch.tensor(0.0)

        self._init_weights()

    def _init_weights(self):
        E, D, H = self.w1.shape
        nn.init.xavier_uniform_(self.w1.reshape(E * D, H))
        nn.init.xavier_uniform_(self.w2.reshape(E * H, D))
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)
        nn.init.trunc_normal_(self.expert_centroids, std=0.02)

    def forward(self, x: torch.Tensor, router_query: torch.Tensor = None) -> torch.Tensor:
        """
        x            : [B, N, D]  token features for expert computation.
        router_query : [B, N, D]  optional routing signal (e.g. cross-layer context).
                       When supplied, routing scores are derived from router_query while
                       expert FFNs still process the original x.  Separating these two
                       inputs prevents cross-layer context from leaking into expert
                       representations, reducing domain-specific over-fitting.
        Returns output of the same shape as x.
        """
        B, N, D = x.shape
        E, H = self.num_experts, self.hidden_dim
        K = max(1, int(round(N * self.capacity_factor / E)))

        # ── 1. Cosine routing ──────────────────────────────────────────────────
        # Normalise tokens and centroids so affinity is cosine-similarity.
        # This matches cosine_top's inductive bias and is scale-invariant.
        # Route from router_query when provided; fall back to x.
        rq    = router_query if router_query is not None else x
        x_r   = F.normalize(rq, dim=-1)                      # [B, N, D]
        c_r   = F.normalize(self.expert_centroids, dim=-1)   # [E, D]
        # Allow temperature to be learned sharper (0.01) but not too uniform (1.0)
        temp  = self.log_temp.exp().clamp(0.01, 1.0)

        # Token-expert affinity [B, N, E] → transpose → [B, E, N]
        logits = torch.einsum('bnd,ed->bne', x_r, c_r) / temp
        if self.training and self.force_uniform_routing:
            logits = torch.zeros_like(logits)
        gates  = F.softmax(logits.transpose(-1, -2), dim=-1)  # [B, E, N]

        # Each expert independently picks its top-K tokens: [B, E, K]
        if self.training and self.router_sampling == 'stochastic':
            top_idx = torch.multinomial(
                gates.reshape(B * E, N),
                num_samples=min(K, N),
                replacement=False
            ).reshape(B, E, -1)
            top_vals = gates.gather(-1, top_idx)
            top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-8)
        elif self.training and self.router_sampling == 'gumbel_topk':
            u = torch.rand_like(gates).clamp_(1e-8, 1.0 - 1e-8)
            gumbel_noise = -torch.log(-torch.log(u))
            noisy_gates = gates + gumbel_noise * self.router_gumbel_temp
            _, top_idx = noisy_gates.topk(K, dim=-1)
            top_vals = gates.gather(-1, top_idx)
            top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-8)
        else:
            top_vals, top_idx = gates.topk(K, dim=-1)
            top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-8)

        # ── 2. Expert diversity loss ───────────────────────────────────────────
        # Goal: push experts to select DIFFERENT tokens per image.
        #
        # Previous bug: averaging gates over the batch (gates.mean(0)) washes out
        # per-image specialisation — two experts can pick completely different tokens
        # in every image yet have identical batch-averaged distributions → overlap ≈ 1
        # and the loss stays constant.
        #
        # Fix: compute pairwise overlap PER IMAGE [B, E, E] then average over the
        # batch.  Gradient flows through gates → logits → expert_centroids, log_temp,
        # nudging centroids apart so each expert selects a different token set.
        selected = torch.zeros_like(gates)                     # [B, E, N]
        selected.scatter_(2, top_idx, top_vals)               # weighted top-k map
        s_n = F.normalize(selected + 1e-8, dim=-1)            # [B, E, N]
        overlap = torch.bmm(s_n, s_n.transpose(1, 2))         # [B, E, E]
        eye_bee = torch.eye(E, dtype=torch.bool, device=x.device).unsqueeze(0)
        sel_overlap_loss = overlap.masked_fill(eye_bee, 0.0).mean()

        c_sim = c_r @ c_r.T                                    # [E, E]
        eye_ee = torch.eye(E, dtype=torch.bool, device=x.device)
        centroid_div_loss = c_sim.masked_fill(eye_ee, 0.0).pow(2).mean()
        self.l_aux = sel_overlap_loss + 0.25 * centroid_div_loss
        self.router_diversity = centroid_div_loss

        # Store gate entropy for optional router entropy regularisation in the
        # outer training loop (GMOE.update).  Higher entropy = softer routing
        # = each expert sees more diverse tokens = less domain-specific locking.
        # gates : [B, E, N] — distribution over N tokens for each expert.
        self.router_entropy = -(gates * torch.log(gates + 1e-8)).sum(dim=-1).mean()

        # Expose raw gates for domain routing alignment in GMOE.update.
        # Stored as [B, E, N]; consumer is responsible for splitting by env.
        # Detached so this buffer doesn't interfere with the main backward pass.
        self.last_gates = gates.detach()

        # ── 3. Gather selected tokens ──────────────────────────────────────────
        idx_D = top_idx.unsqueeze(-1).expand(-1, -1, -1, D)           # [B, E, K, D]
        x_sel = x.unsqueeze(1).expand(-1, E, -1, -1).gather(2, idx_D) # [B, E, K, D]

        # ── 4. Per-expert FFN via batched einsum ───────────────────────────────
        h   = torch.einsum('bekd,edh->bekh', x_sel, self.w1) + self.b1[None, :, None, :]
        h   = self.drop(F.gelu(h))
        out = torch.einsum('bekh,ehd->bekd', h,     self.w2) + self.b2[None, :, None, :]

        # ── 5. Scale by gate weights and scatter back ──────────────────────────
        out = out * top_vals.unsqueeze(-1)                    # [B, E, K, D]

        result = torch.zeros(B, N, D, device=x.device, dtype=x.dtype)
        result.scatter_add_(
            1,
            top_idx.reshape(B, E * K).unsqueeze(-1).expand(-1, -1, D),
            out.reshape(B, E * K, D)
        )
        return result


def _tome_merge(x: torch.Tensor, r: int) -> torch.Tensor:
    """Token Merging (ToMe): merge the `r` most similar token pairs per batch.

    Uses keys from a previous attention pass (stored on the block as `_tome_keys`)
    for bipartite matching; falls back to raw tokens if keys are unavailable.

    Args:
        x: token tensor  [B, N, D]
        r: number of token pairs to merge (0 = no-op)
    Returns:
        merged token tensor  [B, N-r, D]
    """
    if r <= 0:
        return x
    B, N, D = x.shape
    # Need at least 3 tokens (cls + 2 patch tokens) after merging
    r = min(r, (N - 1) // 2)
    if r <= 0:
        return x

    # Split into two sets: A = even indices, B = odd indices (bipartite graph)
    a_idx = torch.arange(0, N - 1, 2, device=x.device)   # source set
    b_idx = torch.arange(1, N,     2, device=x.device)   # destination set

    a = x[:, a_idx]   # [B, |A|, D]
    b = x[:, b_idx]   # [B, |B|, D]

    # Cosine similarity between every (a_i, b_j) pair
    a_norm = F.normalize(a, dim=-1)
    b_norm = F.normalize(b, dim=-1)
    scores = torch.bmm(a_norm, b_norm.transpose(1, 2))   # [B, |A|, |B|]

    # For each a_i find the most similar b_j
    node_max, node_idx = scores.max(dim=-1)               # [B, |A|]

    # Pick the top-r pairs (highest similarity)
    edge_idx = node_max.argsort(dim=-1, descending=True)  # [B, |A|]

    unm_idx = edge_idx[:, r:]    # unmerged a indices
    mrg_idx = edge_idx[:, :r]    # merged a indices

    # Merge: add matched a tokens into their b destination
    dst = b.clone()
    src = a.gather(1, mrg_idx.unsqueeze(-1).expand(-1, -1, D))
    dst_idx = node_idx.gather(1, mrg_idx)                 # which b each merged a maps to
    dst.scatter_add_(1, dst_idx.unsqueeze(-1).expand(-1, -1, D), src)
    dst = dst / 2.0                                        # average the merged pair

    # Collect unmerged tokens from both sets
    unm = a.gather(1, unm_idx.unsqueeze(-1).expand(-1, -1, D))

    # Re-interleave: keep token order roughly consistent (unmerged-a then b-destinations)
    return torch.cat([unm, dst], dim=1)                   # [B, N-r, D]


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.,
        moe_mlp_ratio=None,
        qkv_bias=False,
        drop=0.,
        attn_drop=0.,
        drop_path=0.,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        cur_depth=0,
        moe_layers=None,
        num_experts=6,
        num_expert_hidden_layers=1,
        index_hook=False,
        is_tutel=True,
        router='cosine_top',
        router_top_k=1,
        router_jitter_std=0.05,
        aux_loss_weight=0.01,
        expert_dropout=0.0,
        router_sampling='topk',
        router_gumbel_temp=1.0,
        router_uniform_until_step=0,
        tome_r=0,
        cross_layer_routing=False,
    ):
        super().__init__()

        # ===== Core =====
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.tome_r = int(tome_r)   # tokens to merge after this block (0 = disabled)

        # ===== MoE / MLP config =====
        self.is_moe = False
        self.aux_loss = None
        self.router = router
        self.router_jitter_std = float(router_jitter_std)
        # Use exactly the configured aux weight; do not silently rescale by router type.
        self.aux_loss_weight = float(aux_loss_weight)
        self.router_uniform_until_step = int(router_uniform_until_step)
        self._routing_step = 0

        mlp_hidden_dim = int(dim * mlp_ratio)
        moe_hidden_dim = int(dim * (moe_mlp_ratio or mlp_ratio))

        layer_type = moe_layers[cur_depth] if moe_layers is not None else 'F'

        if layer_type == 'S':
            self.is_moe = True

            if router == 'expert_choice':
                # Expert-Choice routing: each expert selects its top-K tokens.
                # Guarantees perfect load balance — no aux loss needed.
                # Far less noisy than token-choice (cosine_top) when num_experts
                # is large (e.g. 24), because each routing decision is a 1-of-N
                # competition (over tokens) rather than 1-of-E (over experts).
                self.mlp = ExpertChoiceMoE(
                    dim=dim,
                    hidden_dim=moe_hidden_dim,
                    num_experts=num_experts,
                    capacity_factor=1.25,
                    drop=expert_dropout,
                    router_sampling=router_sampling,
                    router_gumbel_temp=router_gumbel_temp,
                )
            elif num_expert_hidden_layers > 1:
                # Deep per-expert MLP (custom implementation, N hidden layers)
                self.mlp = DeepExpertMoE(
                    model_dim=dim,
                    hidden_dim=moe_hidden_dim,
                    num_experts=num_experts,
                    num_hidden_layers=num_expert_hidden_layers,
                    top_k=int(router_top_k),
                    router_jitter_std=self.router_jitter_std,
                    expert_dropout=expert_dropout,
                    router_sampling=router_sampling,
                    router_gumbel_temp=router_gumbel_temp,
                )
            else:
                # Standard 1-hidden-layer expert via tutel (fast fused CUDA kernels).
                # is_gshard_loss=True: tutel computes gShard load-balancing loss and
                # stores it in moe_layer.l_aux after each forward.  Without this flag,
                # l_aux stays 0 so there is no routing-diversity pressure and experts
                # can collapse (all tokens route to the same few experts).
                self.mlp = tutel_moe.moe_layer(
                    gate_type={
                        'type': router,
                        'k': int(router_top_k),
                        'fp32_gate': True,
                        # Gaussian jitter on routing logits before top-k.
                        # Exposed as hparam to avoid early expert collapse / frozen aux.
                        'gate_noise': float(self.router_jitter_std),
                        'capacity_factor': 1.25,
                    },
                    experts={
                        'type': 'ffn',
                        'count_per_node': num_experts,
                        'hidden_size_per_expert': moe_hidden_dim,
                        'activation_fn': F.gelu,
                    },
                    model_dim=dim,
                    batch_prioritized_routing=True,
                    is_gshard_loss=True,
                )

            self.moe_dropout = nn.Dropout(drop)

        else:
            self.mlp = Mlp(
                in_features=dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                drop=drop
            )

        # ===== Cross-layer routing — gated per-slot projection =================
        # Design goals
        # ─────────────
        # 1. Experts see only x_norm (current block features) to avoid learning
        #    domain-specific associations through cached history → less overfitting.
        # 2. The *router* receives an enriched query blending x_norm with recent
        #    history: router_query = x_norm + Σ_i gate_i · proj_i(h_{-i})
        # 3. Per-slot learned gates (sigmoid logits) initialised to −4 ≈ 0.018
        #    keep history near-silent at step 0 (pretrained stability) while
        #    allowing the model to selectively open history channels as needed.
        # 4. Separate LayerNorm per history slot + separate Linear(D→D) projection
        #    so each depth level can contribute a differently transformed signal.
        #    Projections initialised to identity so the initial contribution equals
        #    a small fraction of the normalised history token features.
        # 5. No large 4D→D linear: the total extra parameters are
        #    H × (2·D + D²) ≈ 3 × (384 + 384²) ≈ 443k vs the old 4D×D = 589k,
        #    but more importantly the gated design is sparse by default (most gates
        #    stay closed) rather than dense.
        self.cross_layer_routing = cross_layer_routing and self.is_moe
        self._num_history = 3
        if self.cross_layer_routing:
            self.prev_norms = nn.ModuleList(
                [norm_layer(dim) for _ in range(self._num_history)]
            )
            # Per-slot D→D projection; initialised to identity so that when the
            # gate first opens the contribution is h_i itself (no distortion).
            self.route_hist_projs = nn.ModuleList(
                [nn.Linear(dim, dim, bias=False) for _ in range(self._num_history)]
            )
            for proj in self.route_hist_projs:
                with torch.no_grad():
                    nn.init.eye_(proj.weight)  # identity at init
            # Scalar gate logit per slot; sigmoid(-2) ≈ 0.12 → history starts small
            # but with non-trivial gradient (≈0.105) so gates learn within ~500 steps.
            self.route_gate_logits = nn.Parameter(
                torch.full((self._num_history,), -2.0)
            )

    def set_routing_step(self, step: int):
        self._routing_step = int(step)

    def forward(self, x, domain_index=None, return_attention=False, return_aux=False,
                x_history=None):
        """
        x_history : list of up to _num_history (3) previous block outputs, newest last.
                    Missing slots are zero-padded automatically.
        return_aux: optionally return auxiliary MoE loss.
        """

        # ===== Attention =====
        if return_attention:
            _, attn = self.attn(self.norm1(x), return_attention=True)
            return attn

        x = x + self.drop_path(self.attn(self.norm1(x)))

        # ===== ToMe: merge similar tokens after attention =====
        if self.tome_r > 0:
            x = _tome_merge(x, self.tome_r)

        # ===== FFN / MoE =====
        residual = x
        x_norm = self.norm2(x)

        if self.is_moe:
            if hasattr(self.mlp, 'force_uniform_routing'):
                self.mlp.force_uniform_routing = (
                    self.training and self.router_uniform_until_step > 0
                    and self._routing_step < self.router_uniform_until_step
                )
            # ── Cross-layer routing: build a richer routing query ─────────────
            # router_query accumulates history contributions through learned gates.
            # Experts still receive the clean x_norm so they don't over-fit to
            # cross-layer context that is domain-correlated.
            router_query = None
            if self.cross_layer_routing:
                history = list(x_history) if x_history else []
                # gates: [H] in (0, 1) — start near 0, learned to open per slot
                gates = torch.sigmoid(self.route_gate_logits)
                rq = x_norm
                for i in range(self._num_history):
                    idx = len(history) - 1 - i   # newest-first
                    if idx >= 0:
                        h = self.prev_norms[i](history[idx].detach())  # [B, N, D]
                        h = self.route_hist_projs[i](h)                # [B, N, D]
                        rq = rq + gates[i] * h
                router_query = rq   # enriched query; x_norm unchanged

            moe_out = self.mlp(x_norm, router_query=router_query) \
                if (router_query is not None
                    and isinstance(self.mlp, (DeepExpertMoE, ExpertChoiceMoE))) \
                else self.mlp(x_norm)
            moe_out = self.moe_dropout(moe_out)

            x = residual + self.drop_path(moe_out)

            # aux loss: gShard load-balancing (tutel sets l_aux when is_gshard_loss=True;
            # DeepExpertMoE always sets it; fall back to 0 for safety).
            raw_aux = getattr(self.mlp, 'l_aux', None)
            if raw_aux is None or not isinstance(raw_aux, torch.Tensor):
                raw_aux = torch.tensor(0.0, device=x.device)
            # For cosine_top-style load-balancing losses, the theoretical optimum is
            # approximately 1.0 per MoE layer (not 0).  This makes logs look "frozen"
            # even when routing is healthy.  We center to "excess imbalance" so
            # aux=0 means balanced routing and the metric can decrease meaningfully.
            if self.router in ('cosine_top',):
                raw_aux = torch.relu(raw_aux - 1.0)
            self.aux_loss = raw_aux * self.aux_loss_weight

            if return_aux:
                return x, self.aux_loss

        else:
            x = residual + self.drop_path(self.mlp(x_norm))

        return x


class VisionTransformer(nn.Module):
    """ Vision Transformer

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929

    Includes distillation token & head support for `DeiT: Data-efficient Image Transformers`
        - https://arxiv.org/abs/2012.12877
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, representation_size=None, distilled=False,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., embed_layer=PatchEmbed, norm_layer=None,
                 act_layer=None, weight_init='', moe_layers=None, num_experts=12, moe_mlp_ratio=None,
                 num_expert_hidden_layers=1, index_hook=False, is_tutel=True, router='cosine_top', router_top_k=1,
                 tome_r=0, cross_layer_routing=False, aux_loss_weight=0.01, router_jitter_std=0.05,
                 expert_dropout=0.0, router_sampling='topk', router_gumbel_temp=1.0,
                 router_uniform_until_step=0):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            distilled (bool): model includes a distillation token and head as in DeiT models
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            embed_layer (nn.Module): patch embedding layer
            norm_layer: (nn.Module): normalization layer
            weight_init: (str): weight init scheme
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 2 if distilled else 1
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        # tome_r can be a single int (same for all blocks) or a list of length depth
        if isinstance(tome_r, (list, tuple)):
            tome_r_list = list(tome_r)
        else:
            # Apply ToMe only to later blocks (first 4 blocks are skipped to
            # preserve early feature extraction); skip cls token block (idx 0).
            tome_r_list = [0] * 4 + [int(tome_r)] * (depth - 4)
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, moe_mlp_ratio=moe_mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer,
                cur_depth=i, moe_layers=moe_layers, num_experts=num_experts,
                num_expert_hidden_layers=num_expert_hidden_layers,
                index_hook=index_hook, is_tutel=is_tutel, router=router, router_top_k=router_top_k,
                router_jitter_std=router_jitter_std,
                aux_loss_weight=aux_loss_weight,
                expert_dropout=expert_dropout,
                router_sampling=router_sampling,
                router_gumbel_temp=router_gumbel_temp,
                router_uniform_until_step=router_uniform_until_step,
                tome_r=tome_r_list[i], cross_layer_routing=cross_layer_routing)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        # Representation layer
        if representation_size and not distilled:
            self.num_features = representation_size
            self.pre_logits = nn.Sequential(OrderedDict([
                ('fc', nn.Linear(embed_dim, representation_size)),
                ('act', nn.Tanh())
            ]))
        else:
            self.pre_logits = nn.Identity()

        # Classifier head(s)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()
        self.head_dist = None
        if distilled:
            self.head_dist = nn.Linear(self.embed_dim, self.num_classes) if num_classes > 0 else nn.Identity()

        self.init_weights(weight_init)
        self._ddp_params_and_buffers_to_ignore = list()

    def add_param_to_skip_allreduce(self, param_name):
        self._ddp_params_and_buffers_to_ignore.append(param_name)

    def _count_parameters(self, module, trainable_only=True):
        return sum(
            p.numel() for p in module.parameters()
            if (p.requires_grad or not trainable_only)
        )

    def _infer_num_experts(self, moe_mlp):
        if hasattr(moe_mlp, 'num_global_experts'):
            return int(moe_mlp.num_global_experts)
        if hasattr(moe_mlp, 'experts') and hasattr(moe_mlp.experts, 'fc1'):
            return int(moe_mlp.experts.fc1.shape[0])
        if hasattr(moe_mlp, 'experts'):
            for param in moe_mlp.experts.parameters():
                if param.ndim > 0:
                    return int(param.shape[0])
        return 0

    def parameter_count_report(self, trainable_only=True):
        """
        Return parameter counts for the whole model and for each expert in each MoE layer.

        Handles two expert storage formats:
        - DeepExpertMoE: experts are an nn.ModuleList — count per expert directly.
        - Tutel ffn: experts are stored in batched tensors with shape[0] == num_experts.
        """
        report = {
            'total_model_params': self._count_parameters(self, trainable_only=trainable_only),
            'total_expert_params': 0,
            'moe_layers': [],
        }

        for layer_idx, block in enumerate(self.blocks):
            if not hasattr(block, 'mlp'):
                continue
            mlp = block.mlp

            # Determine if this is any recognised MoE layer type
            is_moe_layer = (
                isinstance(mlp, (DeepExpertMoE, ExpertChoiceMoE))
                or hasattr(mlp, 'experts')
            )
            if not is_moe_layer:
                continue

            num_experts = self._infer_num_experts(mlp)
            if num_experts <= 0:
                continue

            shared_expert_params = 0

            if isinstance(mlp, ExpertChoiceMoE):
                # Stacked tensors: w1 [E,D,H], b1 [E,H], w2 [E,H,D], b2 [E,D]
                # expert_centroids [E, D] and log_temp [1] are shared routing params.
                expert_total = 0
                for name, param in mlp.named_parameters():
                    if trainable_only and not param.requires_grad:
                        continue
                    if name in ('expert_centroids', 'log_temp'):
                        shared_expert_params += param.numel()
                    else:
                        expert_total += param.numel()
                per_expert = expert_total // num_experts
                per_expert_params = [per_expert] * num_experts

            elif isinstance(mlp, DeepExpertMoE):
                # nn.ModuleList of per-expert Sequential modules — count directly
                per_expert_params = [
                    sum(
                        p.numel() for p in expert_module.parameters()
                        if not trainable_only or p.requires_grad
                    )
                    for expert_module in mlp.experts
                ]
            else:
                # Tutel batched format: first dim of each expert tensor == num_experts
                per_expert_params = [0] * num_experts
                for _, param in mlp.experts.named_parameters():
                    if trainable_only and not param.requires_grad:
                        continue
                    if param.ndim > 0 and param.shape[0] == num_experts:
                        params_per_expert = param.numel() // num_experts
                        for expert_idx in range(num_experts):
                            per_expert_params[expert_idx] += params_per_expert
                    else:
                        shared_expert_params += param.numel()

            layer_total_expert_params = sum(per_expert_params)
            report['total_expert_params'] += layer_total_expert_params
            report['moe_layers'].append({
                'layer_index': layer_idx,
                'num_experts': num_experts,
                'per_expert_params': per_expert_params,
                'layer_total_expert_params': layer_total_expert_params,
                'shared_expert_params': shared_expert_params,
            })

        return report

    def init_weights(self, mode=''):
        assert mode in ('jax', 'jax_nlhb', 'nlhb', '')
        head_bias = -math.log(self.num_classes) if 'nlhb' in mode else 0.
        trunc_normal_(self.pos_embed, std=.02)
        if self.dist_token is not None:
            trunc_normal_(self.dist_token, std=.02)
        if mode.startswith('jax'):
            # leave cls token as zeros to match jax impl
            named_apply(partial(_init_vit_weights, head_bias=head_bias, jax_impl=True), self)
        else:
            trunc_normal_(self.cls_token, std=.02)
            self.apply(_init_vit_weights)

    def _init_weights(self, m):
        # this fn left here for compat with downstream users
        _init_vit_weights(m)

    @torch.jit.ignore()
    def load_pretrained(self, checkpoint_path, prefix=''):
        _load_weights(self, checkpoint_path, prefix)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'dist_token'}

    def get_classifier(self):
        if self.dist_token is None:
            return self.head
        else:
            return self.head, self.head_dist

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        if self.num_tokens == 2:
            self.head_dist = nn.Linear(self.embed_dim, self.num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x, domain_index=None):
        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        if self.dist_token is None:
            x = torch.cat((cls_token, x), dim=1)
        else:
            x = torch.cat((cls_token, self.dist_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x_history = []          # sliding window of last 3 block outputs (newest last)
        for blk in self.blocks:
            x = blk(x, domain_index, x_history=x_history)
            x_history.append(x)
            if len(x_history) > 3:
                x_history.pop(0)    # keep at most 3 entries
        x = self.norm(x)
        if self.dist_token is None:
            return self.pre_logits(x[:, 0])
        else:
            return x[:, 0], x[:, 1]

    def set_routing_step(self, step: int):
        for blk in self.blocks:
            if hasattr(blk, 'set_routing_step'):
                blk.set_routing_step(step)

    def forward_features_with_intermediates(self, x, capture_layers=(8, 10), domain_index=None):
        """Return final features plus intermediate token outputs from selected block indices."""
        capture_layers = set(capture_layers)
        intermediates = {}

        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        if self.dist_token is None:
            x = torch.cat((cls_token, x), dim=1)
        else:
            x = torch.cat((cls_token, self.dist_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        x_history = []
        for layer_idx, blk in enumerate(self.blocks):
            x = blk(x, domain_index, x_history=x_history)
            x_history.append(x)
            if len(x_history) > 3:
                x_history.pop(0)
            if layer_idx in capture_layers:
                intermediates[layer_idx] = x

        x = self.norm(x)
        if self.dist_token is None:
            final_features = self.pre_logits(x[:, 0])
        else:
            final_features = (x[:, 0], x[:, 1])
        return final_features, intermediates

    def forward(self, x, domain_index=None):
        x = self.forward_features(x, domain_index)
        if self.head_dist is not None:
            x, x_dist = self.head(x[0]), self.head_dist(x[1])  # x must be a tuple
            if self.training and not torch.jit.is_scripting():
                # during inference, return the average of both classifier predictions
                return x, x_dist
            else:
                return (x + x_dist) / 2
        else:
            x = self.head(x)
        return x

    def get_last_selfattention(self, x):
        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        if self.dist_token is None:
            x = torch.cat((cls_token, x), dim=1)
        else:
            x = torch.cat((cls_token, self.dist_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for i, blk in enumerate(self.blocks):
            if i < len(self.blocks) - 1:
                x = blk(x)
            else:
                # return attention of the last block
                return blk(x, return_attention=True)


def _init_vit_weights(module: nn.Module, name: str = '', head_bias: float = 0., jax_impl: bool = False):
    """ ViT weight initialization
    * When called without n, head_bias, jax_impl args it will behave exactly the same
      as my original init for compatibility with prev hparam / downstream use cases (ie DeiT).
    * When called w/ valid n (module name) and jax_impl=True, will (hopefully) match JAX impl
    """
    if isinstance(module, nn.Linear):
        if name.startswith('head'):
            nn.init.zeros_(module.weight)
            nn.init.constant_(module.bias, head_bias)
        elif name.startswith('pre_logits'):
            lecun_normal_(module.weight)
            nn.init.zeros_(module.bias)
        else:
            if jax_impl:
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    if 'mlp' in name:
                        nn.init.normal_(module.bias, std=1e-6)
                    else:
                        nn.init.zeros_(module.bias)
            else:
                trunc_normal_(module.weight, std=.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    elif jax_impl and isinstance(module, nn.Conv2d):
        # NOTE conv was left to pytorch default in my original init
        lecun_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
        nn.init.zeros_(module.bias)
        nn.init.ones_(module.weight)


@torch.no_grad()
def _load_weights(model: VisionTransformer, checkpoint_path: str, prefix: str = ''):
    """ Load weights from .npz checkpoints for official Google Brain Flax implementation
    """
    import numpy as np

    def _n2p(w, t=True):
        if w.ndim == 4 and w.shape[0] == w.shape[1] == w.shape[2] == 1:
            w = w.flatten()
        if t:
            if w.ndim == 4:
                w = w.transpose([3, 2, 0, 1])
            elif w.ndim == 3:
                w = w.transpose([2, 0, 1])
            elif w.ndim == 2:
                w = w.transpose([1, 0])
        return torch.from_numpy(w)

    w = np.load(checkpoint_path)
    if not prefix and 'opt/target/embedding/kernel' in w:
        prefix = 'opt/target/'

    if hasattr(model.patch_embed, 'backbone'):
        # hybrid
        backbone = model.patch_embed.backbone
        stem_only = not hasattr(backbone, 'stem')
        stem = backbone if stem_only else backbone.stem
        stem.conv.weight.copy_(adapt_input_conv(stem.conv.weight.shape[1], _n2p(w[f'{prefix}conv_root/kernel'])))
        stem.norm.weight.copy_(_n2p(w[f'{prefix}gn_root/scale']))
        stem.norm.bias.copy_(_n2p(w[f'{prefix}gn_root/bias']))
        if not stem_only:
            for i, stage in enumerate(backbone.stages):
                for j, block in enumerate(stage.blocks):
                    bp = f'{prefix}block{i + 1}/unit{j + 1}/'
                    for r in range(3):
                        getattr(block, f'conv{r + 1}').weight.copy_(_n2p(w[f'{bp}conv{r + 1}/kernel']))
                        getattr(block, f'norm{r + 1}').weight.copy_(_n2p(w[f'{bp}gn{r + 1}/scale']))
                        getattr(block, f'norm{r + 1}').bias.copy_(_n2p(w[f'{bp}gn{r + 1}/bias']))
                    if block.downsample is not None:
                        block.downsample.conv.weight.copy_(_n2p(w[f'{bp}conv_proj/kernel']))
                        block.downsample.norm.weight.copy_(_n2p(w[f'{bp}gn_proj/scale']))
                        block.downsample.norm.bias.copy_(_n2p(w[f'{bp}gn_proj/bias']))
        embed_conv_w = _n2p(w[f'{prefix}embedding/kernel'])
    else:
        embed_conv_w = adapt_input_conv(
            model.patch_embed.proj.weight.shape[1], _n2p(w[f'{prefix}embedding/kernel']))
    model.patch_embed.proj.weight.copy_(embed_conv_w)
    model.patch_embed.proj.bias.copy_(_n2p(w[f'{prefix}embedding/bias']))
    model.cls_token.copy_(_n2p(w[f'{prefix}cls'], t=False))
    pos_embed_w = _n2p(w[f'{prefix}Transformer/posembed_input/pos_embedding'], t=False)
    if pos_embed_w.shape != model.pos_embed.shape:
        pos_embed_w = resize_pos_embed(  # resize pos embedding when different size from pretrained weights
            pos_embed_w, model.pos_embed, getattr(model, 'num_tokens', 1), model.patch_embed.grid_size)
    model.pos_embed.copy_(pos_embed_w)
    model.norm.weight.copy_(_n2p(w[f'{prefix}Transformer/encoder_norm/scale']))
    model.norm.bias.copy_(_n2p(w[f'{prefix}Transformer/encoder_norm/bias']))
    if isinstance(model.head, nn.Linear) and model.head.bias.shape[0] == w[f'{prefix}head/bias'].shape[-1]:
        model.head.weight.copy_(_n2p(w[f'{prefix}head/kernel']))
        model.head.bias.copy_(_n2p(w[f'{prefix}head/bias']))
    if isinstance(getattr(model.pre_logits, 'fc', None), nn.Linear) and f'{prefix}pre_logits/bias' in w:
        model.pre_logits.fc.weight.copy_(_n2p(w[f'{prefix}pre_logits/kernel']))
        model.pre_logits.fc.bias.copy_(_n2p(w[f'{prefix}pre_logits/bias']))
    for i, block in enumerate(model.blocks.children()):
        block_prefix = f'{prefix}Transformer/encoderblock_{i}/'
        mha_prefix = block_prefix + 'MultiHeadDotProductAttention_1/'
        block.norm1.weight.copy_(_n2p(w[f'{block_prefix}LayerNorm_0/scale']))
        block.norm1.bias.copy_(_n2p(w[f'{block_prefix}LayerNorm_0/bias']))
        block.attn.qkv.weight.copy_(torch.cat([_n2p(w[f'{mha_prefix}{n}/kernel'], t=False).flatten(1).T for n in ('query', 'key', 'value')]))
        block.attn.qkv.bias.copy_(torch.cat([_n2p(w[f'{mha_prefix}{n}/bias'], t=False).reshape(-1) for n in ('query', 'key', 'value')]))
        block.attn.proj.weight.copy_(_n2p(w[f'{mha_prefix}out/kernel']).flatten(1))
        block.attn.proj.bias.copy_(_n2p(w[f'{mha_prefix}out/bias']))
        for r in range(2):
            if hasattr(block.mlp, 'experts'):
                if r > 0:
                    continue
                experts = block.mlp.experts
                dense_fc1_w = _n2p(w[f'{block_prefix}MlpBlock_3/Dense_0/kernel'])  # [hidden, input]
                dense_fc2_w = _n2p(w[f'{block_prefix}MlpBlock_3/Dense_1/kernel'])  # [input, hidden]
                dense_fc1_b = _n2p(w[f'{block_prefix}MlpBlock_3/Dense_0/bias'])
                dense_fc2_b = _n2p(w[f'{block_prefix}MlpBlock_3/Dense_1/bias'])

                if hasattr(experts, 'fc1') and hasattr(experts, 'fc2'):
                    num_experts = experts.fc1.shape[0]
                    for ind in range(num_experts):
                        experts.fc1[ind].copy_(dense_fc1_w)
                        experts.fc2[ind].copy_(dense_fc2_w)
                        if hasattr(experts, 'fc1_bias'):
                            experts.fc1_bias[ind].copy_(dense_fc1_b)
                        if hasattr(experts, 'fc2_bias'):
                            experts.fc2_bias[ind].copy_(dense_fc2_b)
                elif hasattr(experts, 'batched_fc1_w') and hasattr(experts, 'batched_fc2_w'):
                    # Fused expert layout in newer Tutel releases.
                    num_experts = experts.batched_fc1_w.shape[0]
                    target_h = experts.batched_fc1_w.shape[1]
                    target_i = experts.batched_fc1_w.shape[2]

                    fc1 = dense_fc1_w.new_zeros((target_h, target_i))
                    h1 = min(target_h, dense_fc1_w.shape[0])
                    i1 = min(target_i, dense_fc1_w.shape[1])
                    fc1[:h1, :i1] = dense_fc1_w[:h1, :i1]
                    experts.batched_fc1_w.copy_(fc1.unsqueeze(0).expand(num_experts, -1, -1))

                    # Dense fc2 is [input, hidden], fused fc2 expects [hidden, input].
                    fc2 = dense_fc2_w.new_zeros((target_h, target_i))
                    i2 = min(target_i, dense_fc2_w.shape[0])
                    h2 = min(target_h, dense_fc2_w.shape[1])
                    fc2[:h2, :i2] = dense_fc2_w[:i2, :h2].t()
                    experts.batched_fc2_w.copy_(fc2.unsqueeze(0).expand(num_experts, -1, -1))

                    if hasattr(experts, 'batched_fc1_bias'):
                        if experts.batched_fc1_bias.ndim == 3:
                            b = dense_fc1_b.new_zeros((target_h,))
                            b[:min(target_h, dense_fc1_b.shape[0])] = dense_fc1_b[:min(target_h, dense_fc1_b.shape[0])]
                            experts.batched_fc1_bias.copy_(b.view(1, 1, -1).expand(num_experts, 1, -1))
                        else:
                            b = dense_fc1_b.new_zeros((target_h,))
                            b[:min(target_h, dense_fc1_b.shape[0])] = dense_fc1_b[:min(target_h, dense_fc1_b.shape[0])]
                            experts.batched_fc1_bias.copy_(b.view(1, -1).expand(num_experts, -1))
                    if hasattr(experts, 'batched_fc2_bias'):
                        if experts.batched_fc2_bias.ndim == 3:
                            b = dense_fc2_b.new_zeros((target_i,))
                            b[:min(target_i, dense_fc2_b.shape[0])] = dense_fc2_b[:min(target_i, dense_fc2_b.shape[0])]
                            experts.batched_fc2_bias.copy_(b.view(1, 1, -1).expand(num_experts, 1, -1))
                        else:
                            b = dense_fc2_b.new_zeros((target_i,))
                            b[:min(target_i, dense_fc2_b.shape[0])] = dense_fc2_b[:min(target_i, dense_fc2_b.shape[0])]
                            experts.batched_fc2_bias.copy_(b.view(1, -1).expand(num_experts, -1))
                else:
                    _logger.warning('Skipping expert weight copy for block %d due to unsupported expert layout.', i)
                    continue
            else:
                getattr(block.mlp, f'fc{r + 1}').weight.copy_(_n2p(w[f'{block_prefix}MlpBlock_3/Dense_{r}/kernel']))
                getattr(block.mlp, f'fc{r + 1}').bias.copy_(_n2p(w[f'{block_prefix}MlpBlock_3/Dense_{r}/bias']))
        block.norm2.weight.copy_(_n2p(w[f'{block_prefix}LayerNorm_2/scale']))
        block.norm2.bias.copy_(_n2p(w[f'{block_prefix}LayerNorm_2/bias']))


def resize_pos_embed(posemb, posemb_new, num_tokens=1, gs_new=()):
    # Rescale the grid of position embeddings when loading from state_dict. Adapted from
    # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
    _logger.info('Resized position embedding: %s to %s', posemb.shape, posemb_new.shape)
    ntok_new = posemb_new.shape[1]
    if num_tokens:
        posemb_tok, posemb_grid = posemb[:, :num_tokens], posemb[0, num_tokens:]
        ntok_new -= num_tokens
    else:
        posemb_tok, posemb_grid = posemb[:, :0], posemb[0]
    gs_old = int(math.sqrt(len(posemb_grid)))
    if not len(gs_new):  # backwards compatibility
        gs_new = [int(math.sqrt(ntok_new))] * 2
    assert len(gs_new) >= 2
    _logger.info('Position embedding grid-size from %s to %s', [gs_old, gs_old], gs_new)
    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=gs_new, mode='bicubic', align_corners=False)
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, gs_new[0] * gs_new[1], -1)
    posemb = torch.cat([posemb_tok, posemb_grid], dim=1)
    return posemb


def checkpoint_filter_fn(state_dict, model):
    """ convert patch embedding weight from manual patchify + linear proj to conv"""
    out_dict = {}
    if 'model' in state_dict:
        # For deit models
        state_dict = state_dict['model']
    for k, v in state_dict.items():
        if 'patch_embed.proj.weight' in k and len(v.shape) < 4:
            # For old models that I trained prior to conv based patchification
            O, I, H, W = model.patch_embed.proj.weight.shape
            v = v.reshape(O, -1, H, W)
        elif k == 'pos_embed' and v.shape != model.pos_embed.shape:
            # To resize pos embedding when using model at different size from pretrained weights
            v = resize_pos_embed(
                v, model.pos_embed, getattr(model, 'num_tokens', 1), model.patch_embed.grid_size)
        out_dict[k] = v
    return out_dict


def _create_vision_transformer(variant, pretrained=False, default_cfg=None, **kwargs):
    default_cfg = default_cfg or default_cfgs[variant]
    if kwargs.get('features_only', None):
        raise RuntimeError('features_only not implemented for Vision Transformer models.')

    # NOTE this extra code to support handling of repr size for in21k pretrained models
    default_num_classes = default_cfg['num_classes']
    num_classes = kwargs.get('num_classes', default_num_classes)
    repr_size = kwargs.pop('representation_size', None)
    if repr_size is not None and num_classes != default_num_classes:
        # Remove representation layer if fine-tuning. This may not always be the desired action,
        # but I feel better than doing nothing by default for fine-tuning. Perhaps a better interface?
        _logger.warning("Removing representation layer for fine-tuning.")
        repr_size = None

    model = build_model_with_cfg(
        VisionTransformer, variant, pretrained,
        default_cfg=default_cfg,
        representation_size=repr_size,
        pretrained_filter_fn=checkpoint_filter_fn,
        pretrained_custom_load='npz' in default_cfg['url'],
        **kwargs)
    return model


@register_model
def vit_tiny_patch16_224(pretrained=False, **kwargs):
    """ ViT-Tiny (Vit-Ti/16)
    """
    model_kwargs = dict(patch_size=16, embed_dim=192, depth=12, num_heads=3, **kwargs)
    model = _create_vision_transformer('vit_tiny_patch16_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_tiny_patch16_384(pretrained=False, **kwargs):
    """ ViT-Tiny (Vit-Ti/16) @ 384x384.
    """
    model_kwargs = dict(patch_size=16, embed_dim=192, depth=12, num_heads=3, **kwargs)
    model = _create_vision_transformer('vit_tiny_patch16_384', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_small_patch32_224(pretrained=False, **kwargs):
    """ ViT-Small (ViT-S/32)
    """
    model_kwargs = dict(patch_size=32, embed_dim=384, depth=12, num_heads=6, **kwargs)
    model = _create_vision_transformer('vit_small_patch32_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_small_patch32_384(pretrained=False, **kwargs):
    """ ViT-Small (ViT-S/32) at 384x384.
    """
    model_kwargs = dict(patch_size=32, embed_dim=384, depth=12, num_heads=6, **kwargs)
    model = _create_vision_transformer('vit_small_patch32_384', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_small_patch16_224(pretrained=False, **kwargs):
    """ ViT-Small (ViT-S/16)
    NOTE I've replaced my previous 'small' model definition and weights with the small variant from the DeiT paper
    """
    model_kwargs = dict(patch_size=16, embed_dim=384, depth=12, num_heads=6, **kwargs)
    model = _create_vision_transformer('vit_small_patch16_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_small_patch16_384(pretrained=False, **kwargs):
    """ ViT-Small (ViT-S/16)
    NOTE I've replaced my previous 'small' model definition and weights with the small variant from the DeiT paper
    """
    model_kwargs = dict(patch_size=16, embed_dim=384, depth=12, num_heads=6, **kwargs)
    model = _create_vision_transformer('vit_small_patch16_384', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch32_224(pretrained=False, **kwargs):
    """ ViT-Base (ViT-B/32) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(patch_size=32, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('vit_base_patch32_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch32_384(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/32) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 384x384, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(patch_size=32, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('vit_base_patch32_384', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch16_224(pretrained=False, **kwargs):
    """ ViT-Base (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 224x224, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('vit_base_patch16_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch16_384(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 384x384, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('vit_base_patch16_384', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch8_224(pretrained=False, **kwargs):
    """ ViT-Base (ViT-B/8) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 224x224, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(patch_size=8, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('vit_base_patch8_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_large_patch32_224(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/32) from original paper (https://arxiv.org/abs/2010.11929). No pretrained weights.
    """
    model_kwargs = dict(patch_size=32, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer('vit_large_patch32_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_large_patch32_384(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/32) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 384x384, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(patch_size=32, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer('vit_large_patch32_384', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_large_patch16_224(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/32) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 224x224, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(patch_size=16, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer('vit_large_patch16_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_large_patch16_384(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/16) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-1k weights fine-tuned from in21k @ 384x384, source https://github.com/google-research/vision_transformer.
    """
    model_kwargs = dict(patch_size=16, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer('vit_large_patch16_384', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch16_sam_224(pretrained=False, **kwargs):
    """ ViT-Base (ViT-B/16) w/ SAM pretrained weights. Paper: https://arxiv.org/abs/2106.01548
    """
    # NOTE original SAM weights release worked with representation_size=768
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, representation_size=0, **kwargs)
    model = _create_vision_transformer('vit_base_patch16_sam_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch32_sam_224(pretrained=False, **kwargs):
    """ ViT-Base (ViT-B/32) w/ SAM pretrained weights. Paper: https://arxiv.org/abs/2106.01548
    """
    # NOTE original SAM weights release worked with representation_size=768
    model_kwargs = dict(patch_size=32, embed_dim=768, depth=12, num_heads=12, representation_size=0, **kwargs)
    model = _create_vision_transformer('vit_base_patch32_sam_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_huge_patch14_224(pretrained=False, **kwargs):
    """ ViT-Huge model (ViT-H/14) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(patch_size=14, embed_dim=1280, depth=32, num_heads=16, **kwargs)
    model = _create_vision_transformer('vit_huge_patch14_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_giant_patch14_224(pretrained=False, **kwargs):
    """ ViT-Giant model (ViT-g/14) from `Scaling Vision Transformers` - https://arxiv.org/abs/2106.04560
    """
    model_kwargs = dict(patch_size=14, embed_dim=1408, mlp_ratio=48 / 11, depth=40, num_heads=16, **kwargs)
    model = _create_vision_transformer('vit_giant_patch14_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_gigantic_patch14_224(pretrained=False, **kwargs):
    """ ViT-Gigantic model (ViT-G/14) from `Scaling Vision Transformers` - https://arxiv.org/abs/2106.04560
    """
    model_kwargs = dict(patch_size=14, embed_dim=1664, mlp_ratio=64 / 13, depth=48, num_heads=16, **kwargs)
    model = _create_vision_transformer('vit_gigantic_patch14_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_tiny_patch16_224_in21k(pretrained=False, **kwargs):
    """ ViT-Tiny (Vit-Ti/16).
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    NOTE: this model has valid 21k classifier head and no representation (pre-logits) layer
    """
    model_kwargs = dict(patch_size=16, embed_dim=192, depth=12, num_heads=3, **kwargs)
    model = _create_vision_transformer('vit_tiny_patch16_224_in21k', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_small_patch32_224_in21k(pretrained=False, **kwargs):
    """ ViT-Small (ViT-S/16)
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    NOTE: this model has valid 21k classifier head and no representation (pre-logits) layer
    """
    model_kwargs = dict(patch_size=32, embed_dim=384, depth=12, num_heads=6, **kwargs)
    model = _create_vision_transformer('vit_small_patch32_224_in21k', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_small_patch16_224_in21k(pretrained=False, **kwargs):
    """ ViT-Small (ViT-S/16)
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    NOTE: this model has valid 21k classifier head and no representation (pre-logits) layer
    """
    model_kwargs = dict(patch_size=16, embed_dim=384, depth=12, num_heads=6, **kwargs)
    model = _create_vision_transformer('vit_small_patch16_224_in21k', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch32_224_in21k(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/32) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    NOTE: this model has valid 21k classifier head and no representation (pre-logits) layer
    """
    model_kwargs = dict(
        patch_size=32, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('vit_base_patch32_224_in21k', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch16_224_in21k(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    NOTE: this model has valid 21k classifier head and no representation (pre-logits) layer
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('vit_base_patch16_224_in21k', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch8_224_in21k(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/8) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    NOTE: this model has valid 21k classifier head and no representation (pre-logits) layer
    """
    model_kwargs = dict(
        patch_size=8, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('vit_base_patch8_224_in21k', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_large_patch32_224_in21k(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/32) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    NOTE: this model has a representation layer but the 21k classifier head is zero'd out in original weights
    """
    model_kwargs = dict(
        patch_size=32, embed_dim=1024, depth=24, num_heads=16, representation_size=1024, **kwargs)
    model = _create_vision_transformer('vit_large_patch32_224_in21k', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_large_patch16_224_in21k(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/16) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    NOTE: this model has valid 21k classifier head and no representation (pre-logits) layer
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer('vit_large_patch16_224_in21k', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_huge_patch14_224_in21k(pretrained=False, **kwargs):
    """ ViT-Huge model (ViT-H/14) from original paper (https://arxiv.org/abs/2010.11929).
    ImageNet-21k weights @ 224x224, source https://github.com/google-research/vision_transformer.
    NOTE: this model has a representation layer but the 21k classifier head is zero'd out in original weights
    """
    model_kwargs = dict(
        patch_size=14, embed_dim=1280, depth=32, num_heads=16, representation_size=1280, **kwargs)
    model = _create_vision_transformer('vit_huge_patch14_224_in21k', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def deit_tiny_patch16_224(pretrained=False, **kwargs):
    """ DeiT-tiny model @ 224x224 from paper (https://arxiv.org/abs/2012.12877).
    ImageNet-1k weights from https://github.com/facebookresearch/deit.
    """
    model_kwargs = dict(patch_size=16, embed_dim=192, depth=12, num_heads=3, **kwargs)
    model = _create_vision_transformer('deit_tiny_patch16_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def deit_tiny_patch32_224(pretrained=False, **kwargs):
    """ DeiT-tiny model @ 224x224 with patch32.
    Initializes from DeiT-tiny patch16 checkpoint when pretrained=True using
    safe partial loading (drop incompatible keys + resize pos_embed).
    """
    model = VisionTransformer(
        patch_size=32, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs
    )
    model.default_cfg = default_cfgs['deit_tiny_patch32_224']
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url='https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth',
            map_location='cpu',
            check_hash=True
        )
        state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint

        # Remove known shape-incompatible weights when transferring patch16 -> patch32.
        for key in ('head.weight', 'head.bias', 'patch_embed.proj.weight', 'patch_embed.proj.bias'):
            state_dict.pop(key, None)

        if 'pos_embed' in state_dict and state_dict['pos_embed'].shape != model.pos_embed.shape:
            state_dict['pos_embed'] = resize_pos_embed(
                state_dict['pos_embed'], model.pos_embed, getattr(model, 'num_tokens', 1), model.patch_embed.grid_size
            )

        msg = model.load_state_dict(state_dict, strict=False)
        print(msg)
    return model


@register_model
def deit_small_patch16_224(pretrained=False, **kwargs):
    """ DeiT-small model @ 224x224 from paper (https://arxiv.org/abs/2012.12877).
    ImageNet-1k weights from https://github.com/facebookresearch/deit.
    """
    model_kwargs = dict(patch_size=16, embed_dim=384, depth=12, num_heads=6, **kwargs)
    model = _create_vision_transformer('deit_small_patch16_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def deit_small_patch16_224_depth8(pretrained=False, **kwargs):
    """DeiT-small depth-8 @ 224x224 (custom variant).

    This architecture is intended for checkpoints trained explicitly with 8 blocks.
    """
    model_kwargs = dict(patch_size=16, embed_dim=384, depth=8, num_heads=6, **kwargs)
    # Do not use default timm pretrained loader directly here: official DeiT-small
    # checkpoints are depth-12, so we need explicit block remapping (12 -> 8).
    model = _create_vision_transformer('deit_small_patch16_224_depth8', pretrained=False, **model_kwargs)
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url='https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth',
            map_location='cpu',
            check_hash=True
        )
        state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint

        # Remove classifier head for downstream tasks with different num_classes.
        for key in ('head.weight', 'head.bias', 'head_dist.weight', 'head_dist.bias'):
            state_dict.pop(key, None)

        # Keep early+late blocks to match our depth-pruning strategy:
        # source [0,1,2,3,8,9,10,11] -> target [0..7]
        block_map = {0: 0, 1: 1, 2: 2, 3: 3, 8: 4, 9: 5, 10: 6, 11: 7}
        remapped = {}
        for k, v in state_dict.items():
            if k.startswith('blocks.'):
                parts = k.split('.')
                try:
                    src_idx = int(parts[1])
                except Exception:
                    continue
                if src_idx not in block_map:
                    continue
                parts[1] = str(block_map[src_idx])
                remapped['.'.join(parts)] = v
            else:
                remapped[k] = v

        msg = model.load_state_dict(remapped, strict=False)
        print(msg)
    return model


@register_model
def deit_small_patch32_224(pretrained=False, **kwargs):
    """ DeiT-small model @ 224x224 with patch32.
    No official FB pretrained checkpoint is provided for this exact variant.
    """
    model_kwargs = dict(patch_size=32, embed_dim=384, depth=12, num_heads=6, **kwargs)
    model = _create_vision_transformer('deit_small_patch32_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def deit_base_patch16_224(pretrained=False, **kwargs):
    """ DeiT base model @ 224x224 from paper (https://arxiv.org/abs/2012.12877).
    ImageNet-1k weights from https://github.com/facebookresearch/deit.
    """
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('deit_base_patch16_224', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def deit_base_patch16_384(pretrained=False, **kwargs):
    """ DeiT base model @ 384x384 from paper (https://arxiv.org/abs/2012.12877).
    ImageNet-1k weights from https://github.com/facebookresearch/deit.
    """
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer('deit_base_patch16_384', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def deit_tiny_distilled_patch16_224(pretrained=False, **kwargs):
    """ DeiT-tiny distilled model @ 224x224 from paper (https://arxiv.org/abs/2012.12877).
    ImageNet-1k weights from https://github.com/facebookresearch/deit.
    """
    model_kwargs = dict(patch_size=16, embed_dim=192, depth=12, num_heads=3, **kwargs)
    model = _create_vision_transformer(
        'deit_tiny_distilled_patch16_224', pretrained=pretrained, distilled=True, **model_kwargs)
    return model


@register_model
def deit_small_distilled_patch16_224(pretrained=False, **kwargs):
    """ DeiT-small distilled model @ 224x224 from paper (https://arxiv.org/abs/2012.12877).
    ImageNet-1k weights from https://github.com/facebookresearch/deit.
    """
    model_kwargs = dict(patch_size=16, embed_dim=384, depth=12, num_heads=6, **kwargs)
    model = _create_vision_transformer(
        'deit_small_distilled_patch16_224', pretrained=pretrained, distilled=True, **model_kwargs)
    return model


@register_model
def deit_base_distilled_patch16_224(pretrained=False, **kwargs):
    """ DeiT-base distilled model @ 224x224 from paper (https://arxiv.org/abs/2012.12877).
    ImageNet-1k weights from https://github.com/facebookresearch/deit.
    """
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer(
        'deit_base_distilled_patch16_224', pretrained=pretrained, distilled=True, **model_kwargs)
    return model


@register_model
def deit_base_distilled_patch16_384(pretrained=False, **kwargs):
    """ DeiT-base distilled model @ 384x384 from paper (https://arxiv.org/abs/2012.12877).
    ImageNet-1k weights from https://github.com/facebookresearch/deit.
    """
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer(
        'deit_base_distilled_patch16_384', pretrained=pretrained, distilled=True, **model_kwargs)
    return model


@register_model
def vit_base_patch16_224_miil_in21k(pretrained=False, **kwargs):
    """ ViT-Base (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    Weights taken from: https://github.com/Alibaba-MIIL/ImageNet21K
    """
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, qkv_bias=False, **kwargs)
    model = _create_vision_transformer('vit_base_patch16_224_miil_in21k', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_base_patch16_224_miil(pretrained=False, **kwargs):
    """ ViT-Base (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    Weights taken from: https://github.com/Alibaba-MIIL/ImageNet21K
    """
    model_kwargs = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, qkv_bias=False, **kwargs)
    model = _create_vision_transformer('vit_base_patch16_224_miil', pretrained=pretrained, **model_kwargs)
    return model


@register_model
def vit_relpos_small_patch16_224(pretrained=False, **kwargs):
    """ViT-Small with relative position encoding (timm vit_relpos_small_patch16_224.sw_in1k).

    Same architecture dimensions as DeiT-small (embed_dim=384, depth=12, num_heads=6,
    mlp_ratio=4) but pretrained with Swin-style relative position biases on ImageNet-1K,
    achieving ~81% top-1 vs ~80% for DeiT-small.

    We load the backbone into our standard absolute-pos VisionTransformer:
    - relpos tensors (rel biases; no pos_embed in checkpoint) are dropped via
      relpos_to_standard_vit_filter; our pos_embed is random-initialised fresh.
    - Separate q/k/v attention projections (if any) are merged into qkv.
    - All FFN, LayerNorm, patch_embed, and proj weights load normally.
    """
    from vit_helpers import relpos_to_standard_vit_filter

    def _combined_filter(state_dict, model=None):
        state_dict = relpos_to_standard_vit_filter(state_dict, model)
        return checkpoint_filter_fn(state_dict, model)

    default_cfg = default_cfgs['vit_relpos_small_patch16_224']
    # Use setdefault so callers can override individual dims via **kwargs without
    # getting "multiple values for keyword argument" errors.
    kwargs.setdefault('patch_size', 16)
    kwargs.setdefault('embed_dim', 384)
    kwargs.setdefault('depth', 12)
    kwargs.setdefault('num_heads', 6)
    kwargs.setdefault('mlp_ratio', 4)
    kwargs.setdefault('qkv_bias', True)
    model = build_model_with_cfg(
        VisionTransformer, 'vit_relpos_small_patch16_224', pretrained,
        default_cfg=default_cfg,
        pretrained_filter_fn=_combined_filter,
        pretrained_custom_load=False,
        pretrained_strict=False,
        **kwargs,
    )
    return model

