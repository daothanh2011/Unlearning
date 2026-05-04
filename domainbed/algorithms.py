# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import sys
from itertools import chain

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import wandb
import torch.autograd as autograd
from domainbed.lib.misc import (
    random_pairs_of_minibatches, ParamDict, MovingAverage, l2_between_dicts
)
from copy import deepcopy
import copy

sys.path.append('/home/pnu_r/AMC/MoE/Generalizable-Mixture-of-Experts/domainbed')
from domainbed import vision_transformer
from collections import defaultdict, OrderedDict

try:
    from backpack import backpack, extend
    from backpack.extensions import BatchGrad
except:
    backpack = None

from domainbed import networks
from domainbed.vit_helpers import resolve_checkpoint_or_url
import torchvision.models as models

ALGORITHMS = [
    'ERM',
    'Fish',
    'IRM',
    'GroupDRO',
    'Mixup',
    'MLDG',
    'CORAL',
    'MMD',
    'DANN',
    'CDANN',
    'MTL',
    'SagNet',
    'ARM',
    'VREx',
    'RSC',
    'SD',
    'ANDMask',
    'SANDMask',
    'IGA',
    'SelfReg',
    "Fishr",
    'TRM',
    'IB_ERM',
    'IB_IRM',
    'CAD',
    'CondCAD',
    'GMOE'
]


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError("Algorithm not found: {}".format(algorithm_name))
    return globals()[algorithm_name]


class Algorithm(torch.nn.Module):
    """
    A subclass of Algorithm implements a domain generalization algorithm.
    Subclasses should implement the following:
    - update()
    - predict()
    """
    transforms = {}

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(Algorithm, self).__init__()
        self.hparams = hparams

    def update(self, minibatches, unlabeled=None):
        """
        Perform one update step, given a list of (x, y) tuples for all
        environments.

        Admits an optional list of unlabeled minibatches from the test domains,
        when task is domain_adaptation.
        """
        raise NotImplementedError

    def predict(self, x):
        raise NotImplementedError


class MovingAvg:
    def __init__(self, network):
        self.network = network
        self.network_sma = copy.deepcopy(network)
        self.network_sma.eval()
        self.sma_start_iter = 100
        self.global_iter = 0
        self.sma_count = 0

    def update_sma(self):
        self.global_iter += 1
        if self.global_iter >= self.sma_start_iter:
            self.sma_count += 1
            for param_q, param_k in zip(self.network.parameters(), self.network_sma.parameters()):
                param_k.data = (param_k.data * self.sma_count + param_q.data) / (1. + self.sma_count)
        else:
            for param_q, param_k in zip(self.network.parameters(), self.network_sma.parameters()):
                param_k.data = param_q.data


class ERM_SMA(Algorithm, MovingAvg):
    """
    Empirical Risk Minimization (ERM) with Simple Moving Average (SMA) prediction model
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        Algorithm.__init__(self, input_shape, num_classes, num_domains, hparams)
        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        self.classifier = networks.Classifier(
            self.featurizer.n_outputs,
            num_classes,
            self.hparams['nonlinear_classifier'])
        self.network = nn.Sequential(self.featurizer, self.classifier)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.hparams["lr"],
            weight_decay=self.hparams['weight_decay']
        )
        MovingAvg.__init__(self, self.network)

    def update(self, minibatches, unlabeled=None):
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        loss = F.cross_entropy(self.network(all_x), all_y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.update_sma()
        return {'loss': loss.item()}

    def predict(self, x):
        self.network_sma.eval()
        return self.network_sma(x)


class ERM(Algorithm):
    """
    Empirical Risk Minimization (ERM)
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(ERM, self).__init__(input_shape, num_classes, num_domains,
                                  hparams)
        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        self.classifier = networks.Classifier(
            self.featurizer.n_outputs,
            num_classes,
            self.hparams['nonlinear_classifier'])

        self.network = nn.Sequential(self.featurizer, self.classifier).cuda()
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.hparams["lr"],
            weight_decay=self.hparams['weight_decay']
        )

    def update(self, minibatches, unlabeled=None):
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        loss = F.cross_entropy(self.predict(all_x), all_y)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {'loss': loss.item()}

    def predict(self, x):
        return self.network(x)


class GMOE(Algorithm):
    """
    SFMOE
    """

    # Pretrained arch configs used for backbone pruning weight projection.
    # Only architectures whose pretrained checkpoints have these exact dimensions
    # are supported. mlp_ratio is the dense-block ratio in the pretrained checkpoint.
    _ARCH_DIM_CONFIGS = {
        'deit_tiny_patch16_224':         {'embed_dim': 192, 'num_heads': 3,  'depth': 12, 'patch_size': 16, 'mlp_ratio': 4.0},
        'deit_small_patch16_224':        {'embed_dim': 384, 'num_heads': 6,  'depth': 12, 'patch_size': 16, 'mlp_ratio': 4.0},
        'deit_small_patch16_224_depth8': {'embed_dim': 384, 'num_heads': 6,  'depth': 8,  'patch_size': 16, 'mlp_ratio': 4.0},
        'deit_base_patch16_224':         {'embed_dim': 768, 'num_heads': 12, 'depth': 12, 'patch_size': 16, 'mlp_ratio': 4.0},
        'vit_small_patch16_224':         {'embed_dim': 384, 'num_heads': 6,  'depth': 12, 'patch_size': 16, 'mlp_ratio': 4.0},
        'vit_base_patch16_224':          {'embed_dim': 768, 'num_heads': 12, 'depth': 12, 'patch_size': 16, 'mlp_ratio': 4.0},
        # Relative-position ViT-Small: same dims as DeiT-small, IN-1K pretrained (~81% top-1).
        # Pretrained via timm HF hub (timm/vit_relpos_small_patch16_224.sw_in1k).
        # Relative biases / pos_embed dropped; our absolute pos_embed is reinitialised fresh.
        'vit_relpos_small_patch16_224':  {'embed_dim': 384, 'num_heads': 6,  'depth': 12, 'patch_size': 16, 'mlp_ratio': 4.0},
    }

    @staticmethod
    def _default_moe_layers_for_depth(depth: int, positions=None) -> list:
        """Return a sparse-layer pattern with MoE blocks for a given depth.

        positions: optional list of 0-indexed block indices to make MoE.
                   e.g. [1, 3] puts MoE at blocks 1 and 3 (early layers — better for DG
                   because early layers capture domain-specific texture/style, while late
                   layers remain dense and learn domain-invariant semantic features).
                   Defaults to late-layer placement [8, 10] (legacy behaviour).
        """
        layers = ['F'] * depth
        if positions is not None:
            for idx in positions:
                if 0 <= idx < depth:
                    layers[idx] = 'S'
            return layers
        if depth <= 8:
            # For 8-block backbones, place sparse blocks in later-middle and late stages.
            return ['F', 'F', 'F', 'F', 'S', 'F', 'S', 'F'][:depth]
        # Default 12-block recipe used in prior experiments.
        base = ['F'] * 8 + ['S', 'F'] * 2
        if depth == 12:
            return base
        # Generic fallback: keep early blocks dense, place two sparse blocks in later half.
        s1 = max(1, int(round(depth * 0.60)))
        s2 = max(s1 + 1, int(round(depth * 0.80)))
        s1 = min(s1, depth - 2)
        s2 = min(s2, depth - 1)
        layers[s1] = 'S'
        layers[s2] = 'S'
        return layers

    @staticmethod
    def _compute_keep_blocks(depth: int, prune_ratio: float, moe_block_indices: list) -> list:
        """Return sorted list of original block indices to keep after depth pruning.

        Strategy: always keep the first block, the last block, and all MoE blocks.
        Among the remaining middle blocks, drop the most central ones first
        (research shows middle blocks are most redundant in ViT).
        """
        n_drop = int(round(depth * prune_ratio))
        if n_drop == 0:
            return list(range(depth))

        protected = {0, depth - 1} | set(moe_block_indices)
        droppable = [i for i in range(depth) if i not in protected]

        # Sort by distance from centre ascending — most central = most redundant
        centre = (depth - 1) / 2.0
        droppable_sorted = sorted(droppable, key=lambda i: abs(i - centre))

        # Cap drops so we never drop more than we have droppable blocks
        n_drop = min(n_drop, len(droppable))
        to_drop = set(droppable_sorted[:n_drop])
        keep_blocks = sorted(i for i in range(depth) if i not in to_drop)

        if n_drop < int(round(depth * prune_ratio)):
            print(
                f"[GMOE] depth pruning: requested {prune_ratio:.0%} drop but only "
                f"{n_drop}/{depth} blocks are droppable (first, last, MoE blocks are protected)."
            )
        return keep_blocks

    @staticmethod
    def _remap_depth_pruned_state_dict(state_dict: dict, keep_blocks: list) -> dict:
        """Re-index blocks.{orig}.* → blocks.{new}.* according to keep_blocks.

        Blocks not in keep_blocks are silently dropped.
        All non-block keys (patch_embed, norm, head, …) are passed through unchanged.
        """
        orig_to_new = {orig: new for new, orig in enumerate(keep_blocks)}
        remapped = {}
        for key, val in state_dict.items():
            if key.startswith('blocks.'):
                parts = key.split('.')          # ['blocks', '<idx>', ...]
                orig_idx = int(parts[1])
                if orig_idx in orig_to_new:
                    new_key = 'blocks.' + str(orig_to_new[orig_idx]) + '.' + '.'.join(parts[2:])
                    remapped[new_key] = val
                # else: block is dropped → skip
            else:
                remapped[key] = val
        return remapped

    @staticmethod
    def _compute_pruned_embed_dim(arch, backbone_prune_ratio):
        """Return (pruned_embed_dim, arch_cfg).

        pruned_embed_dim is rounded to the nearest multiple of num_heads so
        that multi-head attention remains valid.
        """
        cfg = GMOE._ARCH_DIM_CONFIGS.get(arch)
        if cfg is None:
            raise ValueError(
                f"Backbone pruning is not supported for arch='{arch}'. "
                f"Supported archs: {sorted(GMOE._ARCH_DIM_CONFIGS)}"
            )
        D = cfg['embed_dim']
        h = cfg['num_heads']
        target = D * (1.0 - backbone_prune_ratio)
        # Round to nearest multiple of h (min value = h so every head has ≥ 1 dim)
        pruned_D = max(h, int(round(target / h)) * h)
        return pruned_D, cfg

    @staticmethod
    def _compute_head_pruned_embed_dim(arch: str, target_num_heads: int):
        """Return (pruned_embed_dim, arch_cfg) when reducing to target_num_heads.

        head_dim is kept fixed (= original_embed_dim / original_num_heads) so the
        per-head capacity is unchanged; only the number of heads (and hence embed_dim)
        is reduced.  The new embed_dim is exactly target_num_heads × head_dim.
        """
        cfg = GMOE._ARCH_DIM_CONFIGS.get(arch)
        if cfg is None:
            raise ValueError(f"Head pruning not supported for arch='{arch}'.")
        head_dim = cfg['embed_dim'] // cfg['num_heads']
        if target_num_heads < 1 or target_num_heads > cfg['num_heads']:
            raise ValueError(
                f"target_num_heads={target_num_heads} out of range for {arch} "
                f"(original num_heads={cfg['num_heads']})."
            )
        pruned_D = target_num_heads * head_dim
        return pruned_D, cfg

    @staticmethod
    def _project_backbone_weights(full_state_dict, D, nD, pretrained_mlp_ratio=4.0):
        """Project a full pretrained ViT state dict (embed_dim=D) to embed_dim=nD.

        Strategy: truncate the first nD dimensions along every axis that
        corresponds to embed_dim.  For QKV weights the per-head block structure
        is preserved (first nD/num_heads dims per head are kept).
        Dense-block MLP weights are projected using the pretrained mlp_ratio so
        that the key shapes always match regardless of what student_mlp_ratio is.
        Head weights are dropped — the pruned model's head is re-initialised.
        """
        H  = int(round(D  * pretrained_mlp_ratio))   # pretrained dense hidden dim
        nH = int(round(nD * pretrained_mlp_ratio))    # projected dense hidden dim

        projected = {}
        for key, w in full_state_dict.items():
            if not torch.is_tensor(w):
                projected[key] = w
                continue
            shape = tuple(w.shape)

            # ── classification head: drop FIRST — must precede shape checks
            #    because head.weight has shape [num_classes, D] which would
            #    otherwise match the generic [*, D] pre_logits rule below.
            if key.startswith('head'):
                pass

            # ── token embeddings ─────────────────────────────────────────
            elif key in ('cls_token', 'dist_token', 'pos_embed'):
                projected[key] = w[..., :nD].contiguous()

            # ── patch projection ─────────────────────────────────────────
            elif key == 'patch_embed.proj.weight':   # [D, in_c, h, w]
                projected[key] = w[:nD].contiguous()
            elif key == 'patch_embed.proj.bias':     # [D]
                projected[key] = w[:nD].contiguous()

            # ── QKV weight  [3D, D] ──────────────────────────────────────
            elif shape == (3 * D, D):
                q = w[    :D,   :D][:nD, :nD]
                k = w[  D:2*D,  :D][:nD, :nD]
                v = w[2*D:3*D,  :D][:nD, :nD]
                projected[key] = torch.cat([q, k, v], dim=0).contiguous()

            # ── QKV bias  [3D] ───────────────────────────────────────────
            elif shape == (3 * D,):
                projected[key] = torch.cat([
                    w[:D][:nD], w[D:2*D][:nD], w[2*D:][:nD]
                ]).contiguous()

            # ── square [D, D]: attn out-proj weight ──────────────────────
            elif shape == (D, D):
                projected[key] = w[:nD, :nD].contiguous()

            # ── 1-D [D]: norms, attn out-proj bias, etc. ─────────────────
            elif shape == (D,):
                projected[key] = w[:nD].contiguous()

            # ── dense MLP fc1.weight  [H, D] ─────────────────────────────
            elif shape == (H, D):
                projected[key] = w[:nH, :nD].contiguous()

            # ── dense MLP fc1.bias  [H] ───────────────────────────────────
            elif shape == (H,):
                projected[key] = w[:nH].contiguous()

            # ── dense MLP fc2.weight  [D, H] ─────────────────────────────
            elif shape == (D, H):
                projected[key] = w[:nD, :nH].contiguous()

            # ── pre_logits.fc.weight  [repr_size, D] ─────────────────────
            elif len(shape) == 2 and shape[1] == D and shape[0] != D:
                projected[key] = w[:, :nD].contiguous()

            else:
                projected[key] = w

        return projected

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(GMOE, self).__init__(input_shape, num_classes, num_domains, hparams)
        self.global_step = 0
        preset_cfg = self._preset_config(self.hparams.get('gmoe_preset', 'medium'))

        student_arch = self.hparams.get('student_arch', preset_cfg['student_arch'])
        student_num_experts = int(self.hparams.get('student_num_experts', preset_cfg['student_num_experts']))
        student_mlp_ratio = float(self.hparams.get('student_mlp_ratio', 4.0))
        student_moe_mlp_ratio = float(self.hparams.get('student_moe_mlp_ratio', preset_cfg['student_moe_mlp_ratio']))
        student_expert_num_hidden_layers = int(self.hparams.get('student_expert_num_hidden_layers', 1))
        student_backbone_prune_ratio = float(self.hparams.get('student_backbone_prune_ratio', 0.0))
        student_depth_prune_ratio = float(self.hparams.get('student_depth_prune_ratio', 0.0))
        _raw_num_heads = self.hparams.get('student_num_heads', -1)
        student_num_heads = int(_raw_num_heads) if _raw_num_heads not in (None, -1, 'null') else None
        student_tome_r = int(self.hparams.get('student_tome_r', 0))
        student_expert_init_from_pretrained = bool(self.hparams.get('student_expert_init_from_pretrained', False))
        student_expert_init_noise = float(self.hparams.get('student_expert_init_noise', 0.01))
        student_drop_path = float(self.hparams.get('student_drop_path_rate', 0.1))
        structured_prune_ratio = float(
            self.hparams.get('student_structured_prune_ratio', self.hparams.get('student_prune_ratio', 0.0))
        )
        structured_prune_target = self.hparams.get('student_structured_prune_target', 'expert_width')
        structured_backbone_shrink = bool(self.hparams.get('student_structured_shrink_backbone', False))
        router = self.hparams.get('router', 'cosine_top')
        router_top_k = int(self.hparams.get('router_top_k', 1))
        router_jitter_std = float(self.hparams.get('router_jitter_std', 0.05))
        router_sampling = str(self.hparams.get('router_sampling', 'topk'))
        router_gumbel_temp = float(self.hparams.get('router_gumbel_temp', 1.0))
        router_uniform_until_step = int(self.hparams.get('router_uniform_until_step', 0))
        self.freeze_router_steps = int(self.hparams.get('freeze_router_steps', 0))
        self.router_diversity_weight = float(self.hparams.get('router_diversity_weight', 0.0))
        moe_aux_loss_weight = float(self.hparams.get('moe_aux_loss_weight', 0.01))
        moe_expert_dropout = float(self.hparams.get('moe_expert_dropout', 0.0))
        self.cross_domain_mixup_alpha = float(self.hparams.get('cross_domain_mixup_alpha', 0.0))
        self.label_smoothing = float(self.hparams.get('label_smoothing', 0.0))
        student_cross_layer_routing = bool(self.hparams.get('student_cross_layer_routing', False))
        student_expert_history_depth = int(self.hparams.get('student_expert_history_depth', 1))
        student_pretrained = bool(self.hparams.get('student_pretrained', True))

        if not student_pretrained and student_expert_init_from_pretrained:
            print("[GMOE] student_pretrained=False, disabling student_expert_init_from_pretrained.")
            student_expert_init_from_pretrained = False

        # From-scratch ViT+MoE needs different optimisation than pretrained fine-tuning.
        # Keep this path explicit so pretrained runs remain unchanged.
        self.scratch_mode = not student_pretrained
        if self.scratch_mode:
            self.scratch_base_lr = float(self.hparams.get('student_scratch_lr', 3e-4))
            self.scratch_weight_decay = float(self.hparams.get('student_scratch_weight_decay', 5e-2))
            self.scratch_warmup_steps = int(self.hparams.get('student_scratch_warmup_steps', 1000))
            self.scratch_grad_clip = float(self.hparams.get('student_scratch_grad_clip', 1.0))
            print(
                f"[GMOE] scratch mode enabled: lr={self.scratch_base_lr}, "
                f"weight_decay={self.scratch_weight_decay}, warmup_steps={self.scratch_warmup_steps}, "
                f"grad_clip={self.scratch_grad_clip}"
            )
        else:
            self.scratch_base_lr = float(self.hparams["lr"])
            self.scratch_weight_decay = float(self.hparams['weight_decay'])
            self.scratch_warmup_steps = 0
            self.scratch_grad_clip = 0.0

        if structured_prune_ratio > 0:
            student_arch, student_num_experts, student_moe_mlp_ratio = self._apply_structured_student_pruning(
                student_arch=student_arch,
                student_num_experts=student_num_experts,
                student_moe_mlp_ratio=student_moe_mlp_ratio,
                prune_ratio=structured_prune_ratio,
                prune_target=structured_prune_target,
                shrink_backbone=structured_backbone_shrink
            )

        # Build sparse-layer pattern from the final student architecture depth.
        student_cfg = GMOE._ARCH_DIM_CONFIGS.get(student_arch, {'depth': 12})
        moe_positions = self.hparams.get('student_moe_layer_positions', None)
        if isinstance(moe_positions, str):
            import json as _json
            moe_positions = _json.loads(moe_positions)
        self.moe_layers = GMOE._default_moe_layers_for_depth(student_cfg['depth'], positions=moe_positions)

        self.model = self._build_vit_moe(
            arch=student_arch,
            num_classes=num_classes,
            pretrained=student_pretrained,
            mlp_ratio=student_mlp_ratio,
            moe_mlp_ratio=student_moe_mlp_ratio,
            num_experts=student_num_experts,
            num_expert_hidden_layers=student_expert_num_hidden_layers,
            drop_path_rate=student_drop_path,
            router=router,
            router_top_k=router_top_k,
            router_jitter_std=router_jitter_std,
            router_sampling=router_sampling,
            router_gumbel_temp=router_gumbel_temp,
            router_uniform_until_step=router_uniform_until_step,
            aux_loss_weight=moe_aux_loss_weight,
            expert_dropout=moe_expert_dropout,
            backbone_prune_ratio=student_backbone_prune_ratio,
            depth_prune_ratio=student_depth_prune_ratio,
            num_heads=student_num_heads,
            tome_r=student_tome_r,
            cross_layer_routing=student_cross_layer_routing,
            expert_history_depth=student_expert_history_depth,
        ).cuda()
        print(
            f"[GMOE] router={router}, router_top_k={router_top_k}, "
            f"aux_loss_weight={moe_aux_loss_weight:.4f}, router_jitter_std={router_jitter_std:.4f}, "
            f"sampling={router_sampling}, expert_dropout={moe_expert_dropout:.3f}, "
            f"label_smoothing={self.label_smoothing:.3f}"
        )
        self._report_moe_backends()

        # Optionally initialise expert weights from the corresponding pretrained
        # dense-block FFN (each expert = pretrained FFN + small noise).
        # This is key when scaling to many experts: avoids cold-start from random init.
        if student_expert_init_from_pretrained:
            arch_fn = getattr(vision_transformer, student_arch)
            _base = arch_fn(pretrained=True)
            _pretrained_sd = {k: v.cpu() for k, v in _base.state_dict().items()}
            del _base
            arch_cfg = GMOE._ARCH_DIM_CONFIGS.get(student_arch, {})
            original_D = arch_cfg.get('embed_dim', 384)

            # Remap block indices to match any depth pruning applied to the student
            if student_depth_prune_ratio > 0.0:
                _moe_indices = [i for i, t in enumerate(['F']*8 + ['S','F']*2) if t == 'S']
                _keep = GMOE._compute_keep_blocks(
                    arch_cfg.get('depth', 12), student_depth_prune_ratio, _moe_indices
                )
                _pretrained_sd = GMOE._remap_depth_pruned_state_dict(_pretrained_sd, _keep)

            # Project to the model's ACTUAL embed_dim — this correctly handles
            # backbone pruning, head pruning, or any combination thereof,
            # because _build_vit_moe may translate head pruning into a backbone
            # ratio that is different from student_backbone_prune_ratio.
            actual_embed_dim = self.model.embed_dim
            if actual_embed_dim != original_D:
                _pretrained_sd = GMOE._project_backbone_weights(
                    _pretrained_sd, original_D, actual_embed_dim, arch_cfg.get('mlp_ratio', 4.0)
                )

            GMOE._init_experts_from_pretrained_ffn(
                self.model, _pretrained_sd, noise_std=student_expert_init_noise
            )
            del _pretrained_sd

        self.use_kd = bool(self.hparams.get('use_kd', True))
        self.kd_alpha = float(self.hparams.get('kd_alpha', 0.7))
        self.kd_temperature = float(self.hparams.get('kd_temperature', 3.0))
        self.kd_start_step = int(self.hparams.get('kd_start_step', 0))
        self.kd_end_step = int(self.hparams.get('kd_end_step', -1))
        self.teacher = None

        teacher_dense_init_state = None
        if self.use_kd:
            teacher_arch = self.hparams.get('teacher_arch', 'deit_small_patch16_224')
            teacher_num_experts = int(self.hparams.get('teacher_num_experts', 12))
            teacher_mlp_ratio = float(self.hparams.get('teacher_mlp_ratio', 4.0))
            teacher_moe_mlp_ratio = float(self.hparams.get('teacher_moe_mlp_ratio', 4.0))
            teacher_drop_path = float(self.hparams.get('teacher_drop_path_rate', 0.1))
            teacher_ckpt_path = self.hparams.get('teacher_ckpt_path', '')
            teacher_pretrained = bool(self.hparams.get('teacher_pretrained', True))

            self.teacher = self._build_vit_moe(
                arch=teacher_arch,
                num_classes=num_classes,
                pretrained=teacher_pretrained,
                mlp_ratio=teacher_mlp_ratio,
                moe_mlp_ratio=teacher_moe_mlp_ratio,
                num_experts=teacher_num_experts,
                drop_path_rate=teacher_drop_path,
                router=router,
                router_top_k=router_top_k,
                router_jitter_std=0.0,
                router_sampling='topk',
                router_gumbel_temp=1.0,
                router_uniform_until_step=0,
                expert_dropout=0.0,
            ).cuda()

            if teacher_ckpt_path:
                resolved_teacher_ckpt = resolve_checkpoint_or_url(str(teacher_ckpt_path).strip())
                if not resolved_teacher_ckpt:
                    raise ValueError("[GMOE] teacher_ckpt_path resolved to empty path.")
                checkpoint = torch.load(resolved_teacher_ckpt, map_location='cpu')
                teacher_state = self._extract_state_dict(checkpoint)
                teacher_state = self._strip_prefix_if_present(teacher_state, 'model.')
                teacher_state = self._strip_prefix_if_present(teacher_state, 'module.')
                # Keep a dense-weight source copy for MoE expert init fallback.
                teacher_dense_init_state = {k: v.cpu() for k, v in teacher_state.items()}
                for cls_key in ('head.weight', 'head.bias', 'head_dist.weight', 'head_dist.bias'):
                    teacher_state.pop(cls_key, None)
                teacher_state, dropped = self._filter_state_dict_for_model(self.teacher, teacher_state)
                load_msg = self.teacher.load_state_dict(teacher_state, strict=False)
                if resolved_teacher_ckpt != str(teacher_ckpt_path).strip():
                    print(f"[GMOE] loaded teacher checkpoint from URL, cached file: {resolved_teacher_ckpt}")
                else:
                    print(f"[GMOE] loaded teacher checkpoint: {resolved_teacher_ckpt}")
                if dropped:
                    print(f"[GMOE] dropped {len(dropped)} mismatched teacher keys before loading.")
                    for k in dropped[:12]:
                        print(f"[GMOE]   dropped key: {k}")
                print(f"[GMOE] teacher load_state_dict: {load_msg}")
            else:
                if teacher_pretrained:
                    print("[GMOE] teacher_ckpt_path not provided; using pretrained initialization for teacher.")
                else:
                    print("[GMOE] teacher_ckpt_path not provided; teacher uses random initialization.")

            # Timm/DeiT checkpoints only have dense mlp.fc1/fc2 — not tutel expert tensors.
            # load_state_dict then leaves batched_fc1_w etc. at ZERO (tutel warnings).
            # KD logits are nonsense unless we copy the pretrained FFN into each expert.
            self._maybe_init_teacher_moe_experts_from_dense(
                teacher_arch,
                teacher_pretrained,
                fallback_dense_state=teacher_dense_init_state
            )

            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad = False
            print(
                f"[GMOE] KD active: teacher={teacher_arch}, "
                f"alpha={self.kd_alpha}, T={self.kd_temperature}, "
                f"start_step={self.kd_start_step}, end_step={self.kd_end_step}"
            )
        else:
            if not self.use_kd:
                print("[GMOE] KD disabled (use_kd=False).")
            else:
                print("[GMOE] WARNING: use_kd=True but teacher failed to build — KD is OFF.")

        param_report = self.model.parameter_count_report(trainable_only=True)
        print(f"[GMOE] total trainable params: {param_report['total_model_params']:,}")
        print(f"[GMOE] total trainable expert params: {param_report['total_expert_params']:,}")
        if param_report['moe_layers']:
            for layer_info in param_report['moe_layers']:
                layer_idx = layer_info['layer_index']
                num_experts = layer_info['num_experts']
                per_expert = layer_info['per_expert_params']
                shared_params = layer_info['shared_expert_params']
                if per_expert and len(set(per_expert)) == 1:
                    each = per_expert[0]
                    print(
                        f"[GMOE] layer {layer_idx}: experts={num_experts}, "
                        f"params/expert={each:,}, layer_expert_total={layer_info['layer_total_expert_params']:,}, "
                        f"shared_expert_params={shared_params:,}"
                    )
                else:
                    print(
                        f"[GMOE] layer {layer_idx}: experts={num_experts}, "
                        f"per_expert_params={per_expert}, layer_expert_total={layer_info['layer_total_expert_params']:,}, "
                        f"shared_expert_params={shared_params:,}"
                    )
        else:
            print("[GMOE] no MoE layers found when counting expert parameters.")
        optim_lr = self.scratch_base_lr if self.scratch_mode else float(self.hparams["lr"])
        optim_wd = self.scratch_weight_decay if self.scratch_mode else float(self.hparams['weight_decay'])
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=optim_lr, weight_decay=optim_wd)
        self.base_lr = float(optim_lr)
        self.lr_schedule = self.hparams.get('lr_schedule', 'cosine')
        self.lr_warmup_steps = int(self.hparams.get('lr_warmup_steps', 500))
        self.lr_warmup_start_ratio = float(self.hparams.get('lr_warmup_start_ratio', 0.1))
        self.lr_total_steps = int(self.hparams.get('lr_total_steps', 20000))
        self.lr_min_ratio = float(self.hparams.get('lr_min_ratio', 0.05))
        self.lr_step_size = int(self.hparams.get('lr_step_size', 5000))
        self.lr_gamma = float(self.hparams.get('lr_gamma', 0.5))
        print(
            f"[GMOE] LR schedule={self.lr_schedule}, base_lr={self.base_lr:.6g}, "
            f"warmup_steps={self.lr_warmup_steps}, total_steps={self.lr_total_steps}, "
            f"min_ratio={self.lr_min_ratio}, step_size={self.lr_step_size}, gamma={self.lr_gamma}"
        )
        self._report_router_grad_status()
        self._router_trainable = True
        if self.freeze_router_steps > 0:
            self._set_router_trainable(False)
            print(f"[GMOE] router frozen for first {self.freeze_router_steps} steps.")

        # ── Domain-generalisation penalty ────────────────────────────────────────
        # 'vrex' (V-Rex): penalise variance of per-env CE → forces uniform loss.
        # 'irm'  (IRM v1): penalise IRM gradient → forces an invariant classifier.
        # Both are annealed in (dg_anneal_steps warm-up where only CE is used).
        self.dg_loss        = self.hparams.get('dg_loss', 'none')
        self.vrex_lambda    = float(self.hparams.get('vrex_lambda', 1.0))
        self.irm_lambda     = float(self.hparams.get('irm_lambda', 1.0))
        self.fishr_lambda   = float(self.hparams.get('fishr_lambda', 0.5))
        self.coral_lambda   = float(self.hparams.get('coral_lambda', 1.0))
        self.dg_anneal_steps = int(self.hparams.get('dg_anneal_steps', 500))
        self.dg_lambda_ramp_steps = int(self.hparams.get('dg_lambda_ramp_steps', 0))
        self.dg_vrex_normalize = bool(self.hparams.get('dg_vrex_normalize', False))
        # Router entropy regularisation: pushes routing toward softer (higher-entropy)
        # distributions across tokens, which discourages domain-specific expert locking.
        self.router_entropy_weight = float(self.hparams.get('router_entropy_weight', 0.0))
        self.router_domain_align_weight = float(self.hparams.get('router_domain_align_weight', 0.0))

        if self.dg_loss != 'none':
            if self.dg_loss == 'vrex':
                lam = self.vrex_lambda
            elif self.dg_loss == 'irm':
                lam = self.irm_lambda
            elif self.dg_loss == 'coral':
                lam = self.coral_lambda
            else:
                lam = self.fishr_lambda
            print(
                f"[GMOE] DG loss={self.dg_loss}, lambda={lam}, anneal_steps={self.dg_anneal_steps}, "
                f"lambda_ramp_steps={self.dg_lambda_ramp_steps}, vrex_normalize={self.dg_vrex_normalize}"
            )
        if self.router_entropy_weight > 0:
            print(f"[GMOE] router entropy weight={self.router_entropy_weight}")
        if self.router_diversity_weight > 0:
            print(f"[GMOE] router diversity weight={self.router_diversity_weight}")
        if self.router_domain_align_weight > 0:
            print(f"[GMOE] router domain-align weight={self.router_domain_align_weight}")
        if self.cross_domain_mixup_alpha > 0:
            print(f"[GMOE] cross-domain mixup alpha={self.cross_domain_mixup_alpha}")

    @staticmethod
    def _preset_config(name):
        presets = {
            'small': {
                'student_arch': 'deit_small_patch16_224',
                'student_num_experts': 12,
                'student_moe_mlp_ratio': 4.0,
            },
            'medium': {
                'student_arch': 'deit_tiny_patch16_224',
                'student_num_experts': 8,
                'student_moe_mlp_ratio': 2.0,
            },
            'compact': {
                'student_arch': 'deit_tiny_patch16_224',
                'student_num_experts': 6,
                'student_moe_mlp_ratio': 2.0,
            }
        }
        return presets.get(name, presets['medium'])

    @staticmethod
    def _strip_prefix_if_present(state_dict, prefix):
        if not isinstance(state_dict, dict) or not state_dict:
            return state_dict
        if all(k.startswith(prefix) for k in state_dict.keys()):
            return {k[len(prefix):]: v for k, v in state_dict.items()}
        return state_dict

    @staticmethod
    def _extract_state_dict(checkpoint):
        if not isinstance(checkpoint, dict):
            return checkpoint

        for key in ('model_dict', 'model', 'state_dict', 'model_state_dict', 'teacher', 'student'):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]

        # Some checkpoints are already raw state dicts.
        tensor_like_vals = sum(1 for v in checkpoint.values() if torch.is_tensor(v))
        if tensor_like_vals > 0 and tensor_like_vals >= max(1, len(checkpoint) // 2):
            return checkpoint

        raise RuntimeError(
            "Unable to find model weights in teacher checkpoint. "
            "Expected one of keys: model_dict/model/state_dict/model_state_dict."
        )

    @staticmethod
    def _filter_state_dict_for_model(model, state_dict):
        if not isinstance(state_dict, dict):
            return state_dict, []
        model_state = model.state_dict()
        filtered = {}
        dropped = []
        for key, val in state_dict.items():
            if key in model_state and torch.is_tensor(val) and val.shape == model_state[key].shape:
                filtered[key] = val
            elif key in model_state:
                dropped.append(key)
        return filtered, dropped

    def _apply_structured_student_pruning(self, student_arch, student_num_experts, student_moe_mlp_ratio, prune_ratio, prune_target='expert_width', shrink_backbone=False):
        # Structured pruning: reduce architectural width, not just zeroing weights.
        prune_ratio = max(0.0, min(0.9, float(prune_ratio)))
        prune_target = str(prune_target).lower()

        pruned_experts = int(student_num_experts)
        pruned_moe_ratio = float(student_moe_mlp_ratio)

        if prune_target in ('expert_width', 'moe_width'):
            pruned_moe_ratio = max(1.0, float(student_moe_mlp_ratio) * (1.0 - prune_ratio))
        elif prune_target in ('experts', 'expert_count'):
            pruned_experts = max(1, int(round(student_num_experts * (1.0 - prune_ratio))))
        elif prune_target == 'all':
            pruned_experts = max(1, int(round(student_num_experts * (1.0 - prune_ratio))))
            pruned_moe_ratio = max(1.0, float(student_moe_mlp_ratio) * (1.0 - prune_ratio))
        else:
            raise ValueError(
                f"Unknown student_structured_prune_target='{prune_target}'. "
                "Use one of: expert_width, experts, all."
            )

        pruned_arch = student_arch
        if shrink_backbone and prune_ratio >= 0.5 and student_arch == 'deit_small_patch16_224':
            pruned_arch = 'deit_tiny_patch16_224'

        print(
            f"[GMOE] applied structured pruning ratio={prune_ratio:.3f}: "
            f"target={prune_target}, "
            f"student_arch={student_arch}->{pruned_arch}, "
            f"num_experts={student_num_experts}->{pruned_experts}, "
            f"moe_mlp_ratio={student_moe_mlp_ratio}->{pruned_moe_ratio:.3f}"
        )
        return pruned_arch, pruned_experts, pruned_moe_ratio

    def _build_vit_moe(self, arch, num_classes, pretrained, mlp_ratio, moe_mlp_ratio, num_experts,
                       drop_path_rate, router, router_top_k, num_expert_hidden_layers=1,
                       backbone_prune_ratio=0.0, depth_prune_ratio=0.0,
                       num_heads=None, tome_r=0, cross_layer_routing=False,
                       expert_history_depth=1, aux_loss_weight=0.01,
                       router_jitter_std=0.05, expert_dropout=0.0, router_sampling='topk',
                       router_gumbel_temp=1.0, router_uniform_until_step=0):
        model_fn = getattr(vision_transformer, arch)

        # Head pruning: exact embed_dim = target_num_heads × head_dim (always divisible
        # by target_num_heads).  We must use this exact value for projection — do NOT
        # re-run _compute_pruned_embed_dim afterward, which rounds to multiples of the
        # *original* num_heads and can break attention (e.g. 258 dim with 4 heads).
        head_pruned_embed_dim = None
        if num_heads is not None:
            head_pruned_embed_dim, arch_cfg_orig = GMOE._compute_head_pruned_embed_dim(arch, num_heads)
            orig_D = arch_cfg_orig['embed_dim']
            implied_ratio = 1.0 - head_pruned_embed_dim / orig_D
            print(
                f"[GMOE] head pruning: {arch}  num_heads {arch_cfg_orig['num_heads']} → {num_heads}  "
                f"embed_dim {orig_D} → {head_pruned_embed_dim}  (effective backbone_prune_ratio≈{implied_ratio:.1%})"
            )
            backbone_prune_ratio = implied_ratio

        # ── Standard path (no weight-space pruning, no depth pruning) ────────────
        if backbone_prune_ratio <= 0.0 and depth_prune_ratio <= 0.0:
            return model_fn(
                pretrained=pretrained,
                num_classes=num_classes,
                moe_layers=self.moe_layers,
                mlp_ratio=mlp_ratio,
                moe_mlp_ratio=moe_mlp_ratio,
                num_experts=num_experts,
                num_expert_hidden_layers=num_expert_hidden_layers,
                is_tutel=True,
                drop_path_rate=drop_path_rate,
                router=router,
                router_top_k=router_top_k,
                router_jitter_std=router_jitter_std,
                aux_loss_weight=aux_loss_weight,
                expert_dropout=expert_dropout,
                router_sampling=router_sampling,
                router_gumbel_temp=router_gumbel_temp,
                router_uniform_until_step=router_uniform_until_step,
                tome_r=tome_r,
                cross_layer_routing=cross_layer_routing,
                expert_history_depth=expert_history_depth,
            )

        # ── Pruning path (backbone and/or depth) ─────────────────────────────────
        arch_cfg       = GMOE._ARCH_DIM_CONFIGS.get(arch)
        if arch_cfg is None:
            raise ValueError(
                f"Pruning is not supported for arch='{arch}'. "
                f"Supported archs: {sorted(GMOE._ARCH_DIM_CONFIGS)}"
            )
        original_D     = arch_cfg['embed_dim']
        original_depth = arch_cfg['depth']
        pretrained_mlr = arch_cfg['mlp_ratio']

        # ── (a) Resolve embed_dim after backbone pruning ──────────────────────────
        if backbone_prune_ratio > 0.0:
            if head_pruned_embed_dim is not None:
                # Exact num_heads × head_dim — must match VisionTransformer.num_heads.
                pruned_D = head_pruned_embed_dim
                print(
                    f"[GMOE] weight projection: embed_dim {original_D} → {pruned_D}  "
                    f"(head-aligned; not re-rounded to original num_heads multiple)"
                )
            else:
                pruned_D, _ = GMOE._compute_pruned_embed_dim(arch, backbone_prune_ratio)
                actual_embed_ratio = 1.0 - pruned_D / original_D
                print(
                    f"[GMOE] backbone pruning: {arch}  embed_dim {original_D} → {pruned_D}  "
                    f"(requested {backbone_prune_ratio:.0%}, actual {actual_embed_ratio:.1%})"
                )
            if mlp_ratio != pretrained_mlr:
                print(
                    f"[GMOE] backbone pruning WARNING: student_mlp_ratio={mlp_ratio} != "
                    f"pretrained mlp_ratio={pretrained_mlr}. Dense-block FFN weights will "
                    f"NOT be loaded from pretrained (shape mismatch)."
                )
        else:
            pruned_D = original_D

        # ── (b) Resolve which blocks to keep after depth pruning ─────────────────
        # MoE block indices in the ORIGINAL 12-block model
        moe_block_indices = [i for i, t in enumerate(self.moe_layers) if t == 'S']

        if depth_prune_ratio > 0.0:
            keep_blocks = GMOE._compute_keep_blocks(
                original_depth, depth_prune_ratio, moe_block_indices
            )
            pruned_depth = len(keep_blocks)
            n_dropped    = original_depth - pruned_depth
            # Recompute moe_layers for the new block order
            pruned_moe_layers = [
                self.moe_layers[orig_idx] for orig_idx in keep_blocks
            ]
            actual_depth_ratio = n_dropped / original_depth
            print(
                f"[GMOE] depth pruning: {arch}  depth {original_depth} → {pruned_depth}  "
                f"(requested {depth_prune_ratio:.0%}, actual {actual_depth_ratio:.0%})  "
                f"kept blocks: {keep_blocks}  moe_layers: {pruned_moe_layers}"
            )
        else:
            keep_blocks       = list(range(original_depth))
            pruned_depth      = original_depth
            pruned_moe_layers = self.moe_layers

        # ── Step 1: load full pretrained dense model ──────────────────────────────
        base_model = model_fn(pretrained=pretrained)
        full_state  = {k: v.cpu() for k, v in base_model.state_dict().items()}
        del base_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ── Step 2: project embed_dim (no-op if backbone_prune_ratio == 0) ────────
        if backbone_prune_ratio > 0.0:
            full_state = GMOE._project_backbone_weights(
                full_state, original_D, pruned_D, pretrained_mlr
            )

        # ── Step 3: remap block indices (no-op if depth_prune_ratio == 0) ─────────
        if depth_prune_ratio > 0.0:
            full_state = GMOE._remap_depth_pruned_state_dict(full_state, keep_blocks)

        # ── Step 4: build the pruned VisionTransformer ────────────────────────────
        # For head pruning, use the requested num_heads; otherwise keep original.
        effective_num_heads = num_heads if num_heads is not None else arch_cfg['num_heads']

        from functools import partial as _partial
        pruned_model = vision_transformer.VisionTransformer(
            img_size=224,
            patch_size=arch_cfg['patch_size'],
            embed_dim=pruned_D,
            depth=pruned_depth,
            num_heads=effective_num_heads,
            mlp_ratio=mlp_ratio,
            moe_mlp_ratio=moe_mlp_ratio,
            moe_layers=pruned_moe_layers,
            num_experts=num_experts,
            num_expert_hidden_layers=num_expert_hidden_layers,
            is_tutel=True,
            drop_path_rate=drop_path_rate,
            router=router,
            router_top_k=router_top_k,
            router_jitter_std=router_jitter_std,
            aux_loss_weight=aux_loss_weight,
            expert_dropout=expert_dropout,
            router_sampling=router_sampling,
            router_gumbel_temp=router_gumbel_temp,
            router_uniform_until_step=router_uniform_until_step,
            num_classes=num_classes,
            qkv_bias=True,
            norm_layer=_partial(nn.LayerNorm, eps=1e-6),
            tome_r=tome_r,
            cross_layer_routing=cross_layer_routing,
            expert_history_depth=expert_history_depth,
        )
        # ── Step 5: filter shape mismatches, then load ────────────────────────────
        filtered_state, shape_dropped = GMOE._filter_state_dict_for_model(
            pruned_model, full_state
        )
        if shape_dropped:
            print(
                f"[GMOE] pruning: {len(shape_dropped)} keys skipped due to shape mismatch "
                f"(keep student_mlp_ratio=4.0 to match pretrained dense FFN): "
                f"{shape_dropped[:4]}{'...' if len(shape_dropped) > 4 else ''}"
            )

        msg = pruned_model.load_state_dict(filtered_state, strict=False)

        unexpected_non_moe = [
            k for k in msg.missing_keys
            if not any(s in k for s in ('expert', 'centroid', 'head'))
        ]
        if unexpected_non_moe:
            print(f"[GMOE] pruning WARNING: unexpectedly missing non-MoE keys: "
                  f"{unexpected_non_moe[:6]}")

        n_total   = len(full_state)
        n_loaded  = len(filtered_state)
        n_skipped = n_total - n_loaded
        print(
            f"[GMOE] pruning: loaded {n_loaded}/{n_total} projected keys "
            f"({n_skipped} skipped — {len(shape_dropped)} shape mismatch, "
            f"{n_skipped - len(shape_dropped)} not in model [MoE + head])"
        )

        return pruned_model

    def _maybe_init_teacher_moe_experts_from_dense(
        self,
        teacher_arch: str,
        teacher_pretrained: bool = True,
        fallback_dense_state: dict = None
    ):
        """If the teacher is MoE but checkpoint had no expert tensors (typical timm
        DeiT .pth), tutel leaves experts at zero — KD targets are meaningless.
        Fill experts from the same-arch timm pretrained dense FFN (noise_std=0)."""
        if self.teacher is None:
            return
        needs_fill = False
        for block in self.teacher.blocks:
            if not getattr(block, 'is_moe', False):
                continue
            mlp = block.mlp
            if hasattr(mlp, 'experts') and hasattr(mlp.experts, 'batched_fc1_w'):
                if float(mlp.experts.batched_fc1_w.detach().abs().max()) < 1e-6:
                    needs_fill = True
                    break
            elif hasattr(mlp, 'experts') and isinstance(mlp.experts, torch.nn.ModuleList):
                if len(mlp.experts) > 0:
                    seq = mlp.experts[0]
                    linears = [m for m in seq if isinstance(m, torch.nn.Linear)]
                    if linears and float(linears[0].weight.detach().abs().max()) < 1e-6:
                        needs_fill = True
                        break
        if not needs_fill:
            return
        dense_sd = None
        if fallback_dense_state:
            dense_sd = {k: v.cpu() for k, v in fallback_dense_state.items()}
        elif teacher_pretrained:
            arch_fn = getattr(vision_transformer, teacher_arch)
            _base = arch_fn(pretrained=True)
            dense_sd = {k: v.cpu() for k, v in _base.state_dict().items()}
            del _base
        else:
            print(
                "[GMOE] teacher experts are zero but no dense fallback is available "
                "(teacher_pretrained=False and no teacher_ckpt_path state)."
            )
            return
        print(
            "[GMOE] teacher: MoE expert weights were zero after checkpoint load; "
            "copying pretrained dense-block FFN into each expert (needed for KD)."
        )
        GMOE._init_experts_from_pretrained_ffn(self.teacher, dense_sd, noise_std=0.0)

    @staticmethod
    def _init_experts_from_pretrained_ffn(model, pretrained_state: dict,
                                          noise_std: float = 0.01):
        """Initialise every expert's fc1/fc2 from the corresponding pretrained
        dense-block FFN weights.

        For tutel experts (batched_fc1_w / batched_fc2_w tensors of shape
        [num_experts, ...]) each expert slot is filled with the pretrained
        weight plus small Gaussian noise so that experts start specialised
        but distinct.

        For DeepExpertMoE (nn.ModuleList) each expert Sequential is similarly
        initialised from the pretrained fc1 / fc2 pair (first and last Linear).

        Args:
            model:            VisionTransformer student model (already on CPU or CUDA).
            pretrained_state: raw pretrained dense state dict (before any
                              block-remapping; keys like 'blocks.8.mlp.fc1.weight').
            noise_std:        std of the additive Gaussian noise per expert copy.
        """
        from domainbed import vision_transformer as _vt
        n_inited = 0
        with torch.no_grad():
            for block_idx, block in enumerate(model.blocks):
                if not getattr(block, 'is_moe', False):
                    continue

                # Look up the pretrained FFN weights for this block index.
                # Keys in pretrained_state use the ORIGINAL block numbering,
                # but after depth-pruning & remapping they now have the NEW index.
                # We must look up via the NEW index (same as block_idx here).
                fc1_w_key = f'blocks.{block_idx}.mlp.fc1.weight'
                fc1_b_key = f'blocks.{block_idx}.mlp.fc1.bias'
                fc2_w_key = f'blocks.{block_idx}.mlp.fc2.weight'
                fc2_b_key = f'blocks.{block_idx}.mlp.fc2.bias'

                if fc1_w_key not in pretrained_state:
                    # No pretrained FFN for this block (e.g. backbone was also pruned
                    # with different embed_dim — shapes may not match); skip silently.
                    continue

                fc1_w = pretrained_state[fc1_w_key]   # [H, D]
                fc1_b = pretrained_state.get(fc1_b_key)
                fc2_w = pretrained_state[fc2_w_key]   # [D, H]
                fc2_b = pretrained_state.get(fc2_b_key)

                mlp = block.mlp

                # ── tutel moe_layer ─────────────────────────────────────────
                if hasattr(mlp, 'experts') and hasattr(mlp.experts, 'batched_fc1_w'):
                    E, H_e, D = mlp.experts.batched_fc1_w.shape   # [E, H_expert, D]
                    # Resize pretrained hidden dim to expert hidden dim (truncate or repeat)
                    H_pre = fc1_w.shape[0]
                    for e in range(E):
                        # fc1: [H_expert, D] from [H_pre, D]
                        if H_pre >= H_e:
                            w1 = fc1_w[:H_e, :D].clone()
                        else:
                            reps = (H_e + H_pre - 1) // H_pre
                            w1 = fc1_w.repeat(reps, 1)[:H_e, :D].clone()
                        mlp.experts.batched_fc1_w[e].copy_(
                            w1 + torch.randn_like(w1) * noise_std
                        )
                        if fc1_b is not None and hasattr(mlp.experts, 'batched_fc1_bias'):
                            b1 = fc1_b[:H_e].clone() if H_pre >= H_e else fc1_b.repeat(reps)[:H_e].clone()
                            mlp.experts.batched_fc1_bias[e].copy_(
                                b1 + torch.randn_like(b1) * noise_std
                            )
                        # fc2: PyTorch nn.Linear weight is [D, H_pre] (out×in).
                        # Tutel batched_fc2_w[e] is [H_expert, D] — see vit_helpers.py
                        # `dense_fc2_w[:i2, :h2].t()` when copying from timm.
                        if H_pre >= H_e:
                            w2_lin = fc2_w[:D, :H_e].clone()
                        else:
                            w2_lin = fc2_w[:D, :].repeat(1, reps)[:D, :H_e].clone()
                        w2_tutel = w2_lin.T.contiguous()
                        mlp.experts.batched_fc2_w[e].copy_(
                            w2_tutel + torch.randn_like(w2_tutel) * noise_std
                        )
                        if fc2_b is not None and hasattr(mlp.experts, 'batched_fc2_bias'):
                            b2 = fc2_b[:D].clone()
                            b2 = b2 + torch.randn_like(b2) * noise_std
                            b2e = mlp.experts.batched_fc2_bias[e]
                            if b2e.ndim == 3:
                                b2e.copy_(b2.view(1, 1, -1).expand_as(b2e))
                            elif b2e.ndim == 2:
                                b2e.copy_(b2.view(1, -1).expand_as(b2e))
                            else:
                                b2e.copy_(b2)
                    n_inited += E

                # ── ExpertChoiceMoE (stacked w1/w2 tensors [E, D_in, H]) ───────
                elif isinstance(mlp, _vt.ExpertChoiceMoE):
                    # w1[e]: [expert_input_dim, H_e]  (in→hidden, transposed vs nn.Linear)
                    # w2[e]: [H_e, D]                 (hidden→out, transposed vs nn.Linear)
                    # expert_input_dim may be K*D when backbone-concat is active.
                    # In that case we fill w1[:, :D, :] from pretrained and zero-init
                    # w1[:, D:, :] so the extra columns start silent (like router init).
                    H_pre = fc1_w.shape[0]    # pretrained hidden dim
                    H_e   = mlp.hidden_dim
                    D_orig = mlp.dim          # original embedding dim
                    with torch.no_grad():
                        for e in range(mlp.num_experts):
                            # fc1_w: [H_pre, D_orig] → transpose → [D_orig, H_e]
                            if H_pre >= H_e:
                                w1_chunk = fc1_w[:H_e, :D_orig].T.clone()   # [D_orig, H_e]
                            else:
                                reps = (H_e + H_pre - 1) // H_pre
                                w1_chunk = fc1_w.repeat(reps, 1)[:H_e, :D_orig].T.clone()
                            # Copy into the first D_orig columns; zero-init the rest (extra history)
                            mlp.w1[e, :D_orig, :].copy_(w1_chunk + torch.randn_like(w1_chunk) * noise_std)
                            if mlp.expert_input_dim > D_orig:
                                nn.init.zeros_(mlp.w1[e, D_orig:, :])

                            if fc1_b is not None:
                                b1 = (fc1_b[:H_e] if H_pre >= H_e
                                      else fc1_b.repeat(reps)[:H_e]).clone()
                                mlp.b1[e].copy_(b1 + torch.randn_like(b1) * noise_std)

                            # fc2_w: [D_orig, H_pre]  → truncate cols → [D_orig, H_e] → T → [H_e, D_orig]
                            if H_pre >= H_e:
                                w2 = fc2_w[:D_orig, :H_e].T.clone()         # [H_e, D_orig]
                            else:
                                w2 = fc2_w[:D_orig, :].repeat(1, reps)[:D_orig, :H_e].T.clone()
                            mlp.w2[e].copy_(w2 + torch.randn_like(w2) * noise_std)

                            if fc2_b is not None:
                                b2 = fc2_b[:D_orig].clone()
                                mlp.b2[e].copy_(b2 + torch.randn_like(b2) * noise_std)

                    n_inited += mlp.num_experts

                # ── DeepExpertMoE (nn.ModuleList of Sequential) ────────────
                elif hasattr(mlp, 'experts') and isinstance(mlp.experts, torch.nn.ModuleList):
                    H_pre, D = fc1_w.shape
                    for e, expert_seq in enumerate(mlp.experts):
                        linears = [m for m in expert_seq if isinstance(m, torch.nn.Linear)]
                        if len(linears) >= 2:
                            first_lin, last_lin = linears[0], linears[-1]
                            H_e = first_lin.out_features
                            if H_pre >= H_e:
                                w1 = fc1_w[:H_e, :D].clone()
                                w2 = fc2_w[:D, :H_e].clone()
                            else:
                                reps = (H_e + H_pre - 1) // H_pre
                                w1 = fc1_w.repeat(reps, 1)[:H_e, :D].clone()
                                w2 = fc2_w[:D, :].repeat(1, reps)[:D, :H_e].clone()
                            # first_lin: Linear(D, H_e)  → weight [H_e, D]  ← fc1 [H_pre, D]
                            # last_lin:  Linear(H_e, D)  → weight [D, H_e]  ← fc2 [D, H_pre]
                            first_lin.weight.copy_(w1 + torch.randn_like(w1) * noise_std)
                            last_lin.weight.copy_(w2 + torch.randn_like(w2) * noise_std)
                            if fc1_b is not None:
                                b1 = fc1_b[:H_e] if H_pre >= H_e else fc1_b.repeat(reps)[:H_e]
                                first_lin.bias.copy_(b1.clone() + torch.randn_like(b1) * noise_std)
                            if fc2_b is not None:
                                last_lin.bias.copy_(fc2_b[:D].clone() + torch.randn(D) * noise_std)
                    n_inited += len(mlp.experts)

        print(f"[GMOE] expert init: initialised {n_inited} experts from pretrained FFN "
              f"(noise_std={noise_std})")

    @torch.no_grad()
    def collect_expert_utilization(self, data_loader, device, n_batches=50):
        """Run `n_batches` of data through the student and tally how often each
        expert is selected by the router.

        Returns a dict: {block_idx: Tensor[num_experts]} with selection counts.
        """
        self.model.eval()
        counts = {}

        # Register forward hooks on every MoE block's router
        hooks = []
        for blk_idx, blk in enumerate(self.model.blocks):
            if not getattr(blk, 'is_moe', False):
                continue
            counts[blk_idx] = None

            def make_hook(idx):
                def hook(module, inp, out):
                    # out is the MoE output tensor; routing info is cached on the mlp
                    mlp = self.model.blocks[idx].mlp
                    if hasattr(mlp, 'l_aux'):
                        # DeepExpertMoE stores last topk_indices in ._last_topk_indices
                        if hasattr(mlp, '_last_topk_indices') and mlp._last_topk_indices is not None:
                            idx_flat = mlp._last_topk_indices.reshape(-1)
                            E = mlp.num_experts
                            c = torch.bincount(idx_flat, minlength=E).cpu()
                            counts[idx] = c if counts[idx] is None else counts[idx] + c
                return hook
            hooks.append(blk.mlp.register_forward_hook(make_hook(blk_idx)))

        # Also patch DeepExpertMoE to cache routing indices
        from domainbed.vision_transformer import DeepExpertMoE as _DeepMoE
        _orig_forward = _DeepMoE.forward

        def _patched_forward(self_moe, x):
            B, N, D = x.shape
            x_flat = x.reshape(-1, D)
            x_norm = torch.nn.functional.normalize(x_flat.detach(), dim=-1)
            c_norm = torch.nn.functional.normalize(self_moe.expert_centroids, dim=-1)
            scores = x_norm @ c_norm.T
            _, topk_indices = scores.topk(self_moe.top_k, dim=-1)
            self_moe._last_topk_indices = topk_indices.detach()
            return _orig_forward(self_moe, x)

        _DeepMoE.forward = _patched_forward

        try:
            for i, batch in enumerate(data_loader):
                if i >= n_batches:
                    break
                x = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
                self.model(x)
        finally:
            for h in hooks:
                h.remove()
            _DeepMoE.forward = _orig_forward
            self.model.train()

        return counts

    def prune_experts_by_utilization(self, keep_ratio: float, data_loader, device, n_batches=50):
        """Remove the least-used experts from every MoE block.

        Steps:
          1. Collect routing counts over `n_batches` of `data_loader`.
          2. For each MoE block, keep the top-`ceil(E × keep_ratio)` experts
             (by total selection count) and discard the rest.
          3. Re-build the expert storage in-place (tutel batched tensors or
             DeepExpertMoE ModuleList).

        Args:
            keep_ratio: fraction of experts to keep (e.g. 0.67 keeps 4 of 6).
            data_loader: any iterable yielding (images, labels, ...) batches.
            n_batches:   number of batches to profile.
        """
        from domainbed.vision_transformer import DeepExpertMoE as _DeepMoE
        import math

        counts = self.collect_expert_utilization(data_loader, device, n_batches)
        if not any(v is not None for v in counts.values()):
            print("[GMOE] expert pruning: no utilization data collected "
                  "(only tutel experts with DeepExpertMoE routing tracking supported).")
            return

        total_pruned = 0
        for blk_idx, blk in enumerate(self.model.blocks):
            if blk_idx not in counts or counts[blk_idx] is None:
                continue
            c = counts[blk_idx].float()
            E = len(c)
            n_keep = max(1, math.ceil(E * keep_ratio))
            if n_keep >= E:
                continue

            keep_indices = c.argsort(descending=True)[:n_keep].sort().values
            drop_indices = [i for i in range(E) if i not in keep_indices.tolist()]

            mlp = blk.mlp

            if isinstance(mlp, _DeepMoE):
                # Keep only the experts at keep_indices
                new_experts = nn.ModuleList([mlp.experts[i] for i in keep_indices.tolist()])
                mlp.experts = new_experts
                mlp.num_experts = n_keep
                # Re-init centroids for kept experts
                old_centroids = mlp.expert_centroids.data
                mlp.expert_centroids = nn.Parameter(old_centroids[keep_indices])
            elif hasattr(mlp, 'experts') and hasattr(mlp.experts, 'batched_fc1_w'):
                # Tutel: slice batched tensors along dim 0
                for attr in ('batched_fc1_w', 'batched_fc1_bias', 'batched_fc2_w', 'batched_fc2_bias'):
                    if hasattr(mlp.experts, attr):
                        old = getattr(mlp.experts, attr)
                        setattr(mlp.experts, attr, nn.Parameter(old[keep_indices]))
            else:
                continue

            n_pruned = E - n_keep
            total_pruned += n_pruned
            print(
                f"[GMOE] expert pruning block {blk_idx}: {E} → {n_keep} experts "
                f"(dropped {n_pruned}; counts were {c.long().tolist()})"
            )

        print(f"[GMOE] expert pruning done: {total_pruned} experts removed across all MoE layers.")

    @staticmethod
    def _merge_distilled_logits(prediction):
        if type(prediction) is tuple:
            return (prediction[0] + prediction[1]) / 2
        return prediction

    def _kd_is_active(self):
        return (
            self.use_kd
            and self.teacher is not None
            and self.global_step >= self.kd_start_step
            and (self.kd_end_step < 0 or self.global_step <= self.kd_end_step)
        )

    def _report_router_grad_status(self):
        """Sanity-check that router parameters are trainable and in optimizer."""
        router_keys = ('mlp.gates', 'cosine_projector', 'temperature', 'sim_matrix', 'expert_centroids', 'log_temp')
        router_params = [(n, p) for n, p in self.model.named_parameters() if any(k in n for k in router_keys)]
        if not router_params:
            print("[GMOE] router grad check: no explicit router parameters found (router may be internal to Tutel).")
            return

        opt_param_ids = {id(p) for pg in self.optimizer.param_groups for p in pg['params']}
        total = len(router_params)
        trainable = sum(1 for _, p in router_params if p.requires_grad)
        in_optimizer = sum(1 for _, p in router_params if p.requires_grad and id(p) in opt_param_ids)
        frozen = [n for n, p in router_params if not p.requires_grad][:8]
        missing = [n for n, p in router_params if p.requires_grad and id(p) not in opt_param_ids][:8]

        print(f"[GMOE] router grad check: total={total}, trainable={trainable}, in_optimizer={in_optimizer}")
        if frozen:
            print(f"[GMOE] router frozen params (first {len(frozen)}): {frozen}")
        if missing:
            print(f"[GMOE] router params missing from optimizer (first {len(missing)}): {missing}")

    def _set_router_trainable(self, trainable: bool):
        """Enable/disable gradients for explicit router parameters."""
        router_keys = ('mlp.gates', 'cosine_projector', 'temperature', 'sim_matrix', 'expert_centroids', 'log_temp')
        changed = 0
        for name, p in self.model.named_parameters():
            if any(k in name for k in router_keys):
                if p.requires_grad != bool(trainable):
                    p.requires_grad = bool(trainable)
                    changed += 1
        self._router_trainable = bool(trainable)
        if changed > 0:
            mode = "unfrozen" if trainable else "frozen"
            print(f"[GMOE] router params {mode}: {changed} tensors toggled.")

    def _report_moe_backends(self):
        """Print which MoE backend each sparse layer is using."""
        backends = []
        for i, blk in enumerate(getattr(self.model, 'blocks', [])):
            if not getattr(blk, 'is_moe', False):
                continue
            mlp = blk.mlp
            if isinstance(mlp, vision_transformer.ExpertChoiceMoE):
                name = 'ExpertChoiceMoE'
            elif isinstance(mlp, vision_transformer.DeepExpertMoE):
                name = 'DeepExpertMoE'
            else:
                name = type(mlp).__name__  # tutel_moe.moe_layer type name
            backends.append(f"{i}:{name}")
        if backends:
            print(f"[GMOE] MoE backends: {', '.join(backends)}")

    def _compute_scheduled_lr(self, step: int) -> float:
        """Compute LR for the current optimization step."""
        # Optional linear warmup from base_lr * start_ratio -> base_lr
        if self.lr_warmup_steps > 0 and step < self.lr_warmup_steps:
            start = self.base_lr * self.lr_warmup_start_ratio
            t = (step + 1) / float(self.lr_warmup_steps)
            return start + (self.base_lr - start) * t

        if self.lr_schedule == 'none':
            return self.base_lr

        if self.lr_schedule == 'step':
            post = max(0, step - self.lr_warmup_steps)
            k = post // max(1, self.lr_step_size)
            return self.base_lr * (self.lr_gamma ** k)

        # Default: cosine schedule
        total = max(self.lr_warmup_steps + 1, self.lr_total_steps)
        post_total = max(1, total - self.lr_warmup_steps)
        post = min(max(0, step - self.lr_warmup_steps), post_total)
        cos_t = 0.5 * (1.0 + np.cos(np.pi * (post / float(post_total))))
        min_lr = self.base_lr * self.lr_min_ratio
        return min_lr + (self.base_lr - min_lr) * cos_t

    def _compute_router_reg(self, env_sizes):
        """Compute router entropy/diversity/domain-alignment loss.

        Call this IMMEDIATELY after model(all_x) and BEFORE any secondary forward
        passes (cross-domain mixup, KD teacher, etc.).  Secondary passes overwrite
        blk.mlp.router_entropy, router_diversity, and last_gates with a different
        batch size, which makes all downstream index arithmetic invalid and causes NaN.
        By computing router_reg first we avoid all snapshot bookkeeping entirely.
        """
        from domainbed.vision_transformer import ExpertChoiceMoE as _EC
        from domainbed.vision_transformer import DeepExpertMoE as _DM

        device = next(self.model.parameters()).device
        loss = torch.tensor(0.0, device=device)

        # Entropy and diversity terms
        if self.router_entropy_weight > 0.0 or self.router_diversity_weight > 0.0:
            for blk in self.model.blocks:
                if not getattr(blk, 'is_moe', False):
                    continue
                if self.router_entropy_weight > 0.0:
                    re = getattr(blk.mlp, 'router_entropy', None)
                    if isinstance(re, torch.Tensor) and re.numel() == 1 and torch.isfinite(re):
                        loss = loss - self.router_entropy_weight * re
                if self.router_diversity_weight > 0.0:
                    rd = getattr(blk.mlp, 'router_diversity', None)
                    if isinstance(rd, torch.Tensor) and rd.numel() == 1 and torch.isfinite(rd):
                        loss = loss + self.router_diversity_weight * rd

        # Domain routing alignment: penalise variance of per-expert utilisation
        # across source environments to prevent domain-correlated expert routing.
        if self.router_domain_align_weight > 0.0 and len(env_sizes) >= 2:
            env_offsets = []
            off = 0
            for sz in env_sizes:
                env_offsets.append((off, off + sz))
                off += sz
            for blk in self.model.blocks:
                if not getattr(blk, 'is_moe', False):
                    continue
                mlp = blk.mlp
                if isinstance(mlp, _EC):
                    gates = getattr(mlp, 'last_gates', None)
                    if isinstance(gates, torch.Tensor) and gates.ndim == 3:
                        B_g = gates.shape[0]
                        valid = [(s, e) for s, e in env_offsets if e <= B_g and e > s]
                        if len(valid) >= 2:
                            g_per_img = gates.mean(dim=-1)   # [B, E]
                            env_means = torch.stack(
                                [g_per_img[s:e].mean(0) for s, e in valid], dim=0
                            )  # [n_env, E]
                            # correction=0: divide by n so var is finite for n=1 too
                            align_var = env_means.var(dim=0, correction=0).clamp(min=0)
                            loss = loss + self.router_domain_align_weight * align_var.mean()
                elif isinstance(mlp, _DM):
                    last_idx = getattr(mlp, '_last_topk_indices', None)
                    if isinstance(last_idx, torch.Tensor):
                        B_total = sum(env_sizes)
                        if B_total > 0 and last_idx.shape[0] % B_total == 0:
                            N_toks = last_idx.shape[0] // B_total
                            E = mlp.num_experts
                            env_freqs = []
                            for s, e in env_offsets:
                                if e > s:
                                    idx_e = last_idx[s * N_toks:e * N_toks].reshape(-1)
                                    cnts = torch.bincount(idx_e, minlength=E).float()
                                    env_freqs.append(cnts / (cnts.sum() + 1e-8))
                            if len(env_freqs) >= 2:
                                gf = torch.stack(env_freqs, dim=0)  # [n_env, E]
                                loss = loss + self.router_domain_align_weight * gf.var(dim=0, correction=0).clamp(min=0).mean()

        # Final guard: any remaining NaN/Inf (e.g. from degenerate routing at init)
        # is zeroed so the training loss is always finite.
        return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

    def _compute_aux_loss(self):
        loss_aux_list = []
        for block in self.model.blocks:
            if getattr(block, 'aux_loss') is not None:
                loss_aux_list.append(block.aux_loss)

        device = next(self.model.parameters()).device
        loss_aux = torch.tensor(0.0, device=device)
        for layer_loss in loss_aux_list:
            loss_aux += layer_loss
        return loss_aux

    def update(self, minibatches, unlabeled=None):
        all_x      = torch.cat([x for x, y in minibatches])
        env_sizes  = [x.shape[0] for x, y in minibatches]
        y_per_env  = [y for _, y in minibatches]

        # Keep routing modules aware of the current optimisation step.
        if hasattr(self.model, 'set_routing_step'):
            self.model.set_routing_step(self.global_step)

        # Optional router freeze warm-up to force shared representation learning
        # before experts start specialising.
        should_train_router = (self.freeze_router_steps <= 0) or (self.global_step >= self.freeze_router_steps)
        if should_train_router != self._router_trainable:
            self._set_router_trainable(should_train_router)

        # ── LR scheduling (warmup + decay) ────────────────────────────────────────
        cur_lr = self._compute_scheduled_lr(self.global_step)
        for pg in self.optimizer.param_groups:
            pg['lr'] = cur_lr

        # ── Single forward pass, then split by environment ───────────────────────
        # For CORAL: capture the CLS features (head input) via a forward hook so we
        # can align backbone feature distributions across envs WITHOUT an extra pass.
        _captured_features: list = []
        if self.dg_loss == 'coral':
            _feat_hook = self.model.head.register_forward_hook(
                lambda m, inp, out: _captured_features.append(inp[0].detach() if not inp[0].requires_grad else inp[0])
            )
        try:
            student_logits = self._merge_distilled_logits(self.model(all_x))
        finally:
            if self.dg_loss == 'coral':
                _feat_hook.remove()
        logits_per_env = student_logits.split(env_sizes)

        # Per-env CE losses (always computed; used for VREx, IRM, or plain mean)
        env_ce = torch.stack([
            F.cross_entropy(l, y, label_smoothing=self.label_smoothing) for l, y in zip(logits_per_env, y_per_env)
        ])
        loss_ce = env_ce.mean()

        # ── Router regularisation (computed HERE, immediately after model(all_x)) ──
        # MUST be before the cross-domain mixup loop: each self.model(x_mix) call
        # overwrites blk.mlp.router_entropy, router_diversity, and last_gates with
        # the smaller mixup batch — reading them afterwards produces NaN/wrong values.
        loss_router_reg = self._compute_router_reg(env_sizes)

        loss_mixup = torch.tensor(0.0, device=all_x.device)

        # Optional cross-domain mixup: pair each domain with the next one and train
        # on convex combinations to improve invariance.
        if self.cross_domain_mixup_alpha > 0 and len(minibatches) > 1:
            alpha = self.cross_domain_mixup_alpha
            n_env = len(minibatches)
            mix_losses = []
            for i in range(n_env):
                x_i, y_i = minibatches[i]
                x_j, y_j = minibatches[(i + 1) % n_env]
                m = min(x_i.shape[0], x_j.shape[0])
                if m <= 1:
                    continue
                x_i = x_i[:m]
                y_i = y_i[:m]
                perm = torch.randperm(x_j.shape[0], device=x_j.device)[:m]
                x_j = x_j[perm]
                y_j = y_j[perm]
                lam = np.random.beta(alpha, alpha)
                lam = max(lam, 1.0 - lam)
                x_mix = lam * x_i + (1.0 - lam) * x_j
                mix_logits = self._merge_distilled_logits(self.model(x_mix))
                mix_ce = (
                    lam * F.cross_entropy(mix_logits, y_i, label_smoothing=self.label_smoothing) +
                    (1.0 - lam) * F.cross_entropy(mix_logits, y_j, label_smoothing=self.label_smoothing)
                )
                mix_losses.append(mix_ce)
            if mix_losses:
                loss_mixup = torch.stack(mix_losses).mean()

        # ── Domain-generalisation penalty ─────────────────────────────────────────
        loss_dg = torch.tensor(0.0, device=all_x.device)
        dg_weight = 0.0
        if self.dg_loss != 'none' and self.global_step >= self.dg_anneal_steps:
            # Optional lambda ramp-up after anneal to avoid abrupt collapse.
            if self.dg_lambda_ramp_steps > 0:
                dg_ramp = min(
                    1.0,
                    (self.global_step - self.dg_anneal_steps + 1) / float(self.dg_lambda_ramp_steps)
                )
            else:
                dg_ramp = 1.0

            if self.dg_loss == 'vrex':
                # V-Rex (Krueger et al., 2021): penalise variance of per-env CE.
                # Intuition: forces the model to achieve similar CE on all source
                # envs → prevents over-fitting to any single domain.
                vrex_term = env_ce.var()
                if self.dg_vrex_normalize:
                    vrex_term = vrex_term / (env_ce.mean().detach() + 1e-6)
                dg_weight = self.vrex_lambda * dg_ramp
                loss_dg = dg_weight * vrex_term

            elif self.dg_loss == 'irm':
                # IRM v1 (Arjovsky et al., 2019): for each env compute the squared
                # gradient of CE w.r.t. a dummy scalar multiplier on the logits.
                # Minimising this gradient forces a classifier that is simultaneously
                # optimal across all environments (invariant risk minimisation).
                scale = torch.tensor(1.0, device=all_x.device, requires_grad=True)
                irm_grads = []
                for l_e, y_e in zip(logits_per_env, y_per_env):
                    ce_e = F.cross_entropy(l_e * scale, y_e, label_smoothing=self.label_smoothing)
                    g = torch.autograd.grad(ce_e, [scale], create_graph=True)[0]
                    irm_grads.append(g ** 2)
                dg_weight = self.irm_lambda * dg_ramp
                loss_dg = dg_weight * torch.stack(irm_grads).mean()

            elif self.dg_loss == 'fishr':
                # Fishr-style gradient variance matching (lightweight variant):
                # match per-environment classifier gradient statistics.
                head_params = [
                    p for n, p in self.model.named_parameters()
                    if p.requires_grad and (n.startswith('head.') or n.startswith('head_dist.'))
                ]
                if head_params:
                    grad_vecs = []
                    for l_e, y_e in zip(logits_per_env, y_per_env):
                        ce_e = F.cross_entropy(l_e, y_e, label_smoothing=self.label_smoothing)
                        grads = torch.autograd.grad(
                            ce_e, head_params, create_graph=True, retain_graph=True, allow_unused=True
                        )
                        flat = [g.reshape(-1) for g in grads if g is not None]
                        if flat:
                            grad_vecs.append(torch.cat(flat))
                    if len(grad_vecs) >= 2:
                        g = torch.stack(grad_vecs, dim=0)
                        g_mean = g.mean(dim=0, keepdim=True)
                        fishr_term = ((g - g_mean) ** 2).mean()
                    else:
                        fishr_term = torch.tensor(0.0, device=all_x.device)
                else:
                    fishr_term = torch.tensor(0.0, device=all_x.device)
                dg_weight = self.fishr_lambda * dg_ramp
                loss_dg = dg_weight * fishr_term

            elif self.dg_loss == 'coral':
                # CORAL (Sun & Saenko 2016) + mean alignment across environments.
                # Penalises both first-order (mean) and second-order (covariance)
                # divergence of the backbone's CLS-token features across environments.
                # Features are captured via a forward hook during model(all_x) above,
                # so this costs NO extra forward pass and gradients flow back into the
                # backbone, directly preventing domain-specific feature learning.
                feats = _captured_features[0] if _captured_features else None
                if feats is not None and feats.ndim == 2:
                    feats_per_env = feats.split(env_sizes)
                    n_envs = len(feats_per_env)
                    coral_term = torch.tensor(0.0, device=all_x.device)
                    # Pairwise mean + covariance alignment
                    for i in range(n_envs):
                        fi = feats_per_env[i]           # [ni, D]
                        mi = fi.mean(0)                 # [D]
                        ci = fi - mi                    # centred features
                        for j in range(i + 1, n_envs):
                            fj = feats_per_env[j]       # [nj, D]
                            mj = fj.mean(0)             # [D]
                            # Mean alignment (L2)
                            coral_term = coral_term + (mi - mj).pow(2).mean()
                            # Covariance alignment (CORAL): ||Ci - Cj||_F^2 / (4D^2)
                            cj = fj - mj
                            D = fi.shape[1]
                            scale = 1.0 / (4.0 * D * D)
                            cov_i = (ci.T @ ci) / max(fi.shape[0] - 1, 1)  # [D, D]
                            cov_j = (cj.T @ cj) / max(fj.shape[0] - 1, 1)  # [D, D]
                            coral_term = coral_term + scale * (cov_i - cov_j).pow(2).sum()
                    n_pairs = max(n_envs * (n_envs - 1) // 2, 1)
                    dg_weight = self.coral_lambda * dg_ramp
                    loss_dg = dg_weight * coral_term / n_pairs

        # (loss_router_reg was computed above, right after model(all_x))

        # ── Auxiliary MoE diversity / load-balance loss ───────────────────────────
        loss_aux = self._compute_aux_loss()
        loss_kd  = torch.tensor(0.0, device=all_x.device)

        if self._kd_is_active():
            with torch.no_grad():
                teacher_logits = self._merge_distilled_logits(self.teacher(all_x))
            temperature = self.kd_temperature
            loss_kd = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=1),
                F.softmax(teacher_logits / temperature, dim=1),
                reduction='batchmean'
            ) * (temperature ** 2)
            loss = (
                (1.0 - self.kd_alpha) * loss_ce
                + self.kd_alpha * loss_kd
                + loss_aux
                + loss_dg
                + loss_mixup
                + loss_router_reg
            )
        else:
            loss = loss_ce + loss_aux + loss_dg + loss_mixup + loss_router_reg

        self.optimizer.zero_grad()
        loss.backward()
        if self.scratch_mode and self.scratch_grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.scratch_grad_clip)
        self.optimizer.step()
        self.global_step += 1

        return {
            'loss':     loss.item(),
            'loss_ce':  loss_ce.item(),
            'loss_kd':  loss_kd.item(),
            'loss_aux': loss_aux.item(),
            'loss_dg':  loss_dg.item(),
            'loss_mixup': loss_mixup.item(),
            'loss_router_reg': loss_router_reg.item(),
            'dg_weight': float(dg_weight),
            'lr':       float(cur_lr),
        }

    def predict(self, x, forward_feature=False):
        if forward_feature:
            return self.model.forward_features(x)
        else:
            prediction = self.model(x)
            return self._merge_distilled_logits(prediction)


class Fish(Algorithm):
    """
    Implementation of Fish, as seen in Gradient Matching for Domain
    Generalization, Shi et al. 2021.
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(Fish, self).__init__(input_shape, num_classes, num_domains,
                                   hparams)
        self.input_shape = input_shape
        self.num_classes = num_classes

        self.network = networks.WholeFish(input_shape, num_classes, hparams)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.hparams["lr"],
            weight_decay=self.hparams['weight_decay']
        )
        self.optimizer_inner_state = None

    def create_clone(self, device):
        self.network_inner = networks.WholeFish(self.input_shape, self.num_classes, self.hparams,
                                                weights=self.network.state_dict()).to(device)
        self.optimizer_inner = torch.optim.Adam(
            self.network_inner.parameters(),
            lr=self.hparams["lr"],
            weight_decay=self.hparams['weight_decay']
        )
        if self.optimizer_inner_state is not None:
            self.optimizer_inner.load_state_dict(self.optimizer_inner_state)

    def fish(self, meta_weights, inner_weights, lr_meta):
        meta_weights = ParamDict(meta_weights)
        inner_weights = ParamDict(inner_weights)
        meta_weights += lr_meta * (inner_weights - meta_weights)
        return meta_weights

    def update(self, minibatches, unlabeled=None):
        self.create_clone(minibatches[0][0].device)

        for x, y in minibatches:
            loss = F.cross_entropy(self.network_inner(x), y)
            self.optimizer_inner.zero_grad()
            loss.backward()
            self.optimizer_inner.step()

        self.optimizer_inner_state = self.optimizer_inner.state_dict()
        meta_weights = self.fish(
            meta_weights=self.network.state_dict(),
            inner_weights=self.network_inner.state_dict(),
            lr_meta=self.hparams["meta_lr"]
        )
        self.network.reset_weights(meta_weights)

        return {'loss': loss.item()}

    def predict(self, x):
        return self.network(x)


class AbstractDANN(Algorithm):
    """Domain-Adversarial Neural Networks (abstract class)"""

    def __init__(self, input_shape, num_classes, num_domains,
                 hparams, conditional, class_balance):

        super(AbstractDANN, self).__init__(input_shape, num_classes, num_domains,
                                           hparams)

        self.register_buffer('update_count', torch.tensor([0]))
        self.conditional = conditional
        self.class_balance = class_balance

        # Algorithms
        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        self.classifier = networks.Classifier(
            self.featurizer.n_outputs,
            num_classes,
            self.hparams['nonlinear_classifier'])
        self.discriminator = networks.MLP(self.featurizer.n_outputs,
                                          num_domains, self.hparams)
        self.class_embeddings = nn.Embedding(num_classes,
                                             self.featurizer.n_outputs)

        # Optimizers
        self.disc_opt = torch.optim.Adam(
            (list(self.discriminator.parameters()) +
             list(self.class_embeddings.parameters())),
            lr=self.hparams["lr_d"],
            weight_decay=self.hparams['weight_decay_d'],
            betas=(self.hparams['beta1'], 0.9))

        self.gen_opt = torch.optim.Adam(
            (list(self.featurizer.parameters()) +
             list(self.classifier.parameters())),
            lr=self.hparams["lr_g"],
            weight_decay=self.hparams['weight_decay_g'],
            betas=(self.hparams['beta1'], 0.9))

    def update(self, minibatches, unlabeled=None):
        device = "cuda" if minibatches[0][0].is_cuda else "cpu"
        self.update_count += 1
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        all_z = self.featurizer(all_x)
        if self.conditional:
            disc_input = all_z + self.class_embeddings(all_y)
        else:
            disc_input = all_z
        disc_out = self.discriminator(disc_input)
        disc_labels = torch.cat([
            torch.full((x.shape[0],), i, dtype=torch.int64, device=device)
            for i, (x, y) in enumerate(minibatches)
        ])

        if self.class_balance:
            y_counts = F.one_hot(all_y).sum(dim=0)
            weights = 1. / (y_counts[all_y] * y_counts.shape[0]).float()
            disc_loss = F.cross_entropy(disc_out, disc_labels, reduction='none')
            disc_loss = (weights * disc_loss).sum()
        else:
            disc_loss = F.cross_entropy(disc_out, disc_labels)

        disc_softmax = F.softmax(disc_out, dim=1)
        input_grad = autograd.grad(disc_softmax[:, disc_labels].sum(),
                                   [disc_input], create_graph=True)[0]
        grad_penalty = (input_grad ** 2).sum(dim=1).mean(dim=0)
        disc_loss += self.hparams['grad_penalty'] * grad_penalty

        d_steps_per_g = self.hparams['d_steps_per_g_step']
        if (self.update_count.item() % (1 + d_steps_per_g) < d_steps_per_g):

            self.disc_opt.zero_grad()
            disc_loss.backward()
            self.disc_opt.step()
            return {'disc_loss': disc_loss.item()}
        else:
            all_preds = self.classifier(all_z)
            classifier_loss = F.cross_entropy(all_preds, all_y)
            gen_loss = (classifier_loss +
                        (self.hparams['lambda'] * -disc_loss))
            self.disc_opt.zero_grad()
            self.gen_opt.zero_grad()
            gen_loss.backward()
            self.gen_opt.step()
            return {'gen_loss': gen_loss.item()}

    def predict(self, x):
        return self.classifier(self.featurizer(x))


class DANN(AbstractDANN):
    """Unconditional DANN"""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(DANN, self).__init__(input_shape, num_classes, num_domains,
                                   hparams, conditional=False, class_balance=False)


#
#
# class CDANN(AbstractDANN):
#     """Conditional DANN"""
#
#     def __init__(self, input_shape, num_classes, num_domains, hparams):
#         super(CDANN, self).__init__(input_shape, num_classes, num_domains,
#                                     hparams, conditional=True, class_balance=True)
#
#
class IRM(ERM):
    """Invariant Risk Minimization"""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        super(IRM, self).__init__(input_shape, num_classes, num_domains,
                                  hparams)
        self.register_buffer('update_count', torch.tensor([0]))

    @staticmethod
    def _irm_penalty(logits, y):
        device = "cuda" if logits[0][0].is_cuda else "cpu"
        scale = torch.tensor(1.).to(device).requires_grad_()
        loss_1 = F.cross_entropy(logits[::2] * scale, y[::2])
        loss_2 = F.cross_entropy(logits[1::2] * scale, y[1::2])
        grad_1 = autograd.grad(loss_1, [scale], create_graph=True)[0]
        grad_2 = autograd.grad(loss_2, [scale], create_graph=True)[0]
        result = torch.sum(grad_1 * grad_2)
        return result

    def update(self, minibatches, unlabeled=None):
        device = "cuda" if minibatches[0][0].is_cuda else "cpu"
        penalty_weight = (self.hparams['irm_lambda'] if self.update_count
                                                        >= self.hparams['irm_penalty_anneal_iters'] else
                          1.0)
        nll = 0.
        penalty = 0.

        all_x = torch.cat([x for x, y in minibatches])
        all_logits = self.network(all_x)
        all_logits_idx = 0
        for i, (x, y) in enumerate(minibatches):
            logits = all_logits[all_logits_idx:all_logits_idx + x.shape[0]]
            all_logits_idx += x.shape[0]
            nll += F.cross_entropy(logits, y)
            penalty += self._irm_penalty(logits, y)
        nll /= len(minibatches)
        penalty /= len(minibatches)
        loss = nll + (penalty_weight * penalty)

        if self.update_count == self.hparams['irm_penalty_anneal_iters']:
            # Reset Adam, because it doesn't like the sharp jump in gradient
            # magnitudes that happens at this step.
            self.optimizer = torch.optim.Adam(
                self.network.parameters(),
                lr=self.hparams["lr"],
                weight_decay=self.hparams['weight_decay'])

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.update_count += 1
        return {'loss': loss.item(), 'nll': nll.item(),
                'penalty': penalty.item()}


class Fishr(Algorithm):
    "Invariant Gradients variances for Out-of-distribution Generalization"

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        assert backpack is not None, "Install backpack with: 'pip install backpack-for-pytorch==1.3.0'"
        super(Fishr, self).__init__(input_shape, num_classes, num_domains, hparams)
        self.num_domains = num_domains

        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        self.classifier = extend(
            networks.Classifier(
                self.featurizer.n_outputs,
                num_classes,
                self.hparams['nonlinear_classifier'],
            )
        )
        self.network = nn.Sequential(self.featurizer, self.classifier)

        self.register_buffer("update_count", torch.tensor([0]))
        self.bce_extended = extend(nn.CrossEntropyLoss(reduction='none'))
        self.ema_per_domain = [
            MovingAverage(ema=self.hparams["ema"], oneminusema_correction=True)
            for _ in range(self.num_domains)
        ]
        self._init_optimizer()

    def _init_optimizer(self):
        self.optimizer = torch.optim.Adam(
            list(self.featurizer.parameters()) + list(self.classifier.parameters()),
            lr=self.hparams["lr"],
            weight_decay=self.hparams["weight_decay"],
        )

    def update(self, minibatches, unlabeled=False):
        assert len(minibatches) == self.num_domains
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        len_minibatches = [x.shape[0] for x, y in minibatches]

        all_z = self.featurizer(all_x)
        all_logits = self.classifier(all_z)

        penalty = self.compute_fishr_penalty(all_logits, all_y, len_minibatches)
        all_nll = F.cross_entropy(all_logits, all_y)

        penalty_weight = 0
        if self.update_count >= self.hparams["penalty_anneal_iters"]:
            penalty_weight = self.hparams["lambda"]
            if self.update_count == self.hparams["penalty_anneal_iters"] != 0:
                # Reset Adam as in IRM or V-REx, because it may not like the sharp jump in
                # gradient magnitudes that happens at this step.
                self._init_optimizer()
        self.update_count += 1

        objective = all_nll + penalty_weight * penalty
        self.optimizer.zero_grad()
        objective.backward()
        self.optimizer.step()

        return {'loss': objective.item(), 'nll': all_nll.item(), 'penalty': penalty.item()}

    def compute_fishr_penalty(self, all_logits, all_y, len_minibatches):
        dict_grads = self._get_grads(all_logits, all_y)
        grads_var_per_domain = self._get_grads_var_per_domain(dict_grads, len_minibatches)
        return self._compute_distance_grads_var(grads_var_per_domain)

    def _get_grads(self, logits, y):
        self.optimizer.zero_grad()
        loss = self.bce_extended(logits, y).sum()
        with backpack(BatchGrad()):
            loss.backward(
                inputs=list(self.classifier.parameters()), retain_graph=True, create_graph=True
            )

        # compute individual grads for all samples across all domains simultaneously
        dict_grads = OrderedDict(
            [
                (name, weights.grad_batch.clone().view(weights.grad_batch.size(0), -1))
                for name, weights in self.classifier.named_parameters()
            ]
        )
        return dict_grads

    def _get_grads_var_per_domain(self, dict_grads, len_minibatches):
        # grads var per domain
        grads_var_per_domain = [{} for _ in range(self.num_domains)]
        for name, _grads in dict_grads.items():
            all_idx = 0
            for domain_id, bsize in enumerate(len_minibatches):
                env_grads = _grads[all_idx:all_idx + bsize]
                all_idx += bsize
                env_mean = env_grads.mean(dim=0, keepdim=True)
                env_grads_centered = env_grads - env_mean
                grads_var_per_domain[domain_id][name] = (env_grads_centered).pow(2).mean(dim=0)

        # moving average
        for domain_id in range(self.num_domains):
            grads_var_per_domain[domain_id] = self.ema_per_domain[domain_id].update(
                grads_var_per_domain[domain_id]
            )

        return grads_var_per_domain

    def _compute_distance_grads_var(self, grads_var_per_domain):

        # compute gradient variances averaged across domains
        grads_var = OrderedDict(
            [
                (
                    name,
                    torch.stack(
                        [
                            grads_var_per_domain[domain_id][name]
                            for domain_id in range(self.num_domains)
                        ],
                        dim=0
                    ).mean(dim=0)
                )
                for name in grads_var_per_domain[0].keys()
            ]
        )

        penalty = 0
        for domain_id in range(self.num_domains):
            penalty += l2_between_dicts(grads_var_per_domain[domain_id], grads_var)
        return penalty / self.num_domains

    def predict(self, x):
        return self.network(x)

