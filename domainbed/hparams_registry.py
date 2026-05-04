# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import numpy as np

from domainbed.lib import misc


def _define_hparam(hparams, hparam_name, default_val, random_val_fn):
    hparams[hparam_name] = (hparams, hparam_name, default_val, random_val_fn)


def _hparams(algorithm, dataset, random_seed):
    """
    Global registry of hyperparams. Each entry is a (default, random) tuple.
    New algorithms / networks / etc. should add entries here.
    """
    SMALL_IMAGES = ['Debug28', 'RotatedMNIST', 'ColoredMNIST']

    hparams = {}

    def _hparam(name, default_val, random_val_fn):
        """Define a hyperparameter. random_val_fn takes a RandomState and
        returns a random hyperparameter value."""
        # assert (name not in hparams)
        random_state = np.random.RandomState(
            misc.seed_hash(random_seed, name)
        )
        hparams[name] = (default_val, random_val_fn(random_state))

    # Unconditional hparam definitions.

    _hparam('data_augmentation', True, lambda r: True)
    _hparam('resnet18', False, lambda r: False)
    _hparam('resnet_dropout', 0., lambda r: r.choice([0., 0.1, 0.5]))
    _hparam('class_balanced', False, lambda r: False)
    # TODO: nonlinear classifiers disabled
    _hparam('nonlinear_classifier', False,
            lambda r: bool(r.choice([False, False])))
    hparams["optimizer"] = ("adam", "adam")

    hparams["val_augment"] = (False, False)  # augmentation for in-domain validation set
    hparams["freeze_bn"] = (True, True)
    hparams["pretrained"] = (True, True)  # only for ResNet
    # Algorithm-specific hparam definitions. Each block of code below
    # corresponds to exactly one algorithm.

    if algorithm in ['DANN', 'CDANN']:
        _hparam('lambda', 1.0, lambda r: 10 ** r.uniform(-2, 2))
        _hparam('weight_decay_d', 0., lambda r: 10 ** r.uniform(-6, -2))
        _hparam('d_steps_per_g_step', 1, lambda r: int(2 ** r.uniform(0, 3)))
        _hparam('grad_penalty', 0., lambda r: 10 ** r.uniform(-2, 1))
        _hparam('beta1', 0.5, lambda r: r.choice([0., 0.5]))
        _hparam('mlp_width', 256, lambda r: int(2 ** r.uniform(6, 10)))
        _hparam('mlp_depth', 3, lambda r: int(r.choice([3, 4, 5])))
        _hparam('mlp_dropout', 0., lambda r: r.choice([0., 0.1, 0.5]))

    elif algorithm == 'Fish':
        _hparam('meta_lr', 0.5, lambda r: r.choice([0.05, 0.1, 0.5]))

    elif algorithm == "RSC":
        _hparam('rsc_f_drop_factor', 1 / 3, lambda r: r.uniform(0, 0.5))
        _hparam('rsc_b_drop_factor', 1 / 3, lambda r: r.uniform(0, 0.5))

    elif algorithm == "SagNet":
        _hparam('sag_w_adv', 0.1, lambda r: 10 ** r.uniform(-2, 1))

    elif algorithm == "IRM" or algorithm == 'IRM_IN21k':
        _hparam('irm_lambda', 1e2, lambda r: 10 ** r.uniform(-1, 5))
        _hparam('irm_penalty_anneal_iters', 500,
                lambda r: int(10 ** r.uniform(0, 4)))

    elif algorithm == "Mixup":
        _hparam('mixup_alpha', 0.2, lambda r: 10 ** r.uniform(-1, -1))

    elif algorithm == "GroupDRO":
        _hparam('groupdro_eta', 1e-2, lambda r: 10 ** r.uniform(-3, -1))

    elif algorithm == "MMD" or algorithm == "CORAL":
        _hparam('mmd_gamma', 1., lambda r: 10 ** r.uniform(-1, 1))

    elif algorithm == "MLDG":
        _hparam('mldg_beta', 1., lambda r: 10 ** r.uniform(-1, 1))

    elif algorithm == "MTL":
        _hparam('mtl_ema', .99, lambda r: r.choice([0.5, 0.9, 0.99, 1.]))

    elif algorithm == "VREx":
        _hparam('vrex_lambda', 1e1, lambda r: 10 ** r.uniform(-1, 5))
        _hparam('vrex_penalty_anneal_iters', 500,
                lambda r: int(10 ** r.uniform(0, 4)))

    elif algorithm == "SD":
        _hparam('sd_reg', 0.1, lambda r: 10 ** r.uniform(-5, -1))

    elif algorithm == "ANDMask":
        _hparam('tau', 1, lambda r: r.uniform(0.5, 1.))

    elif algorithm == "IGA":
        _hparam('penalty', 1000, lambda r: 10 ** r.uniform(1, 5))

    elif algorithm == "SANDMask":
        _hparam('tau', 1.0, lambda r: r.uniform(0.0, 1.))
        _hparam('k', 1e+1, lambda r: 10 ** r.uniform(-3, 5))

    elif algorithm == "Fishr":
        _hparam('lambda', 1000., lambda r: 10 ** r.uniform(1., 4.))
        _hparam('penalty_anneal_iters', 1500, lambda r: int(r.uniform(0., 5000.)))
        _hparam('ema', 0.95, lambda r: r.uniform(0.90, 0.99))

    elif algorithm == "TRM":
        _hparam('cos_lambda', 1e-4, lambda r: 10 ** r.uniform(-5, 0))
        _hparam('iters', 200, lambda r: int(10 ** r.uniform(0, 4)))
        _hparam('groupdro_eta', 1e-2, lambda r: 10 ** r.uniform(-3, -1))

    elif algorithm == "IB_ERM":
        _hparam('ib_lambda', 1e2, lambda r: 10 ** r.uniform(-1, 5))
        _hparam('ib_penalty_anneal_iters', 500,
                lambda r: int(10 ** r.uniform(0, 4)))

    elif algorithm == "IB_IRM":
        _hparam('irm_lambda', 1e2, lambda r: 10 ** r.uniform(-1, 5))
        _hparam('irm_penalty_anneal_iters', 500,
                lambda r: int(10 ** r.uniform(0, 4)))
        _hparam('ib_lambda', 1e2, lambda r: 10 ** r.uniform(-1, 5))
        _hparam('ib_penalty_anneal_iters', 500,
                lambda r: int(10 ** r.uniform(0, 4)))

    elif algorithm == "CAD" or algorithm == "CondCAD":
        _hparam('lmbda', 1e-1, lambda r: r.choice([1e-4, 1e-3, 1e-2, 1e-1, 1, 1e1, 1e2]))
        _hparam('temperature', 0.1, lambda r: r.choice([0.05, 0.1]))
        _hparam('is_normalized', False, lambda r: False)
        _hparam('is_project', False, lambda r: False)
        _hparam('is_flipped', True, lambda r: True)

    # Dataset-and-algorithm-specific hparam definitions. Each block of code
    # below corresponds to exactly one hparam. Avoid nested conditionals.

    if dataset in SMALL_IMAGES:
        _hparam('lr', 1e-3, lambda r: 10 ** r.uniform(-4.5, -2.5))
    else:
        _hparam('lr', 3e-5, lambda r: 10 ** r.uniform(-5, -3.5))

    if dataset in SMALL_IMAGES:
        _hparam('weight_decay', 0., lambda r: 0.)
    else:
        _hparam('weight_decay', 0., lambda r: 10 ** r.uniform(-6, -2))

    if dataset in SMALL_IMAGES:
        _hparam('batch_size', 64, lambda r: int(2 ** r.uniform(3, 9)))
    elif algorithm == 'ARM':
        _hparam('batch_size', 8, lambda r: 8)
    elif dataset == 'DomainNet':
        _hparam('batch_size', 32, lambda r: int(2 ** r.uniform(3, 5)))
    else:
        _hparam('batch_size', 32, lambda r: int(2 ** r.uniform(3, 5.5)))

    if algorithm in ['DANN', 'CDANN'] and dataset in SMALL_IMAGES:
        _hparam('lr_g', 1e-3, lambda r: 10 ** r.uniform(-4.5, -2.5))
    elif algorithm in ['DANN', 'CDANN']:
        _hparam('lr_g', 5e-5, lambda r: 10 ** r.uniform(-5, -3.5))

    if algorithm in ['DANN', 'CDANN'] and dataset in SMALL_IMAGES:
        _hparam('lr_d', 1e-3, lambda r: 10 ** r.uniform(-4.5, -2.5))
    elif algorithm in ['DANN', 'CDANN']:
        _hparam('lr_d', 5e-5, lambda r: 10 ** r.uniform(-5, -3.5))

    if algorithm in ['DANN', 'CDANN'] and dataset in SMALL_IMAGES:
        _hparam('weight_decay_g', 0., lambda r: 0.)
    elif algorithm in ['DANN', 'CDANN']:
        _hparam('weight_decay_g', 0., lambda r: 10 ** r.uniform(-6, -2))

    if 'GMOE' in algorithm:
        _hparam('gmoe_preset', 'medium', lambda r: r.choice(['small', 'medium', 'compact']))
        _hparam('student_arch', 'deit_tiny_patch16_224', lambda r: r.choice(['deit_tiny_patch16_224']))
        _hparam('student_num_experts', 8, lambda r: r.choice([6, 8]))
        _hparam('student_mlp_ratio', 4.0, lambda r: r.choice([4.0]))
        _hparam('student_moe_mlp_ratio', 2.0, lambda r: r.choice([2.0, 3.0, 4.0]))
        _hparam('student_drop_path_rate', 0.1, lambda r: r.choice([0.05, 0.1]))
        # Structured pruning controls architecture shrinkage (experts / expert width).
        _hparam('student_structured_prune_ratio', 0.0, lambda r: r.choice([0.0, 0.2, 0.4, 0.6]))
        _hparam('student_structured_prune_target', 'expert_width', lambda r: r.choice(['expert_width', 'experts', 'all']))
        # Backward-compat alias; if provided by old scripts it is interpreted as structured ratio.
        _hparam('student_prune_ratio', 0.0, lambda r: r.choice([0.0, 0.2, 0.4, 0.6]))
        _hparam('student_structured_shrink_backbone', False, lambda r: r.choice([False, True]))
        # expert_choice: each expert selects its top-K tokens (no aux loss,
        # perfect load balance, best choice when num_experts is large).
        # cosine_top: each token selects top-k experts (classic token-choice).
        _hparam('router', 'cosine_top', lambda r: r.choice(['cosine_top', 'expert_choice']))
        _hparam('router_top_k', 1, lambda r: r.choice([1, 2]))
        # Routing mode:
        # - topk        : deterministic top-k (default)
        # - stochastic  : sample experts from softmax probabilities
        # - gumbel_topk : top-k after additive Gumbel noise
        _hparam('router_sampling', 'topk', lambda r: r.choice(['topk', 'stochastic', 'gumbel_topk']))
        _hparam('router_gumbel_temp', 1.0, lambda r: r.choice([0.5, 1.0, 1.5]))
        # MoE auxiliary loss weight: scales the load-balancing / diversity loss for each
        # MoE block before summing into the total loss.
        # Default 0.01 matches the Switch Transformer recommendation.
        # expert_choice router multiplies this by 3× internally for a stronger diversity signal.
        # Good search range: [0.01, 0.05, 0.1, 0.5].
        _hparam('moe_aux_loss_weight', 0.01, lambda r: r.choice([0.01, 0.05, 0.1, 0.5]))
        # Router jitter (Gaussian noise on routing logits before top-k).
        # Helps avoid early routing collapse where loss_aux becomes almost static.
        _hparam('router_jitter_std', 0.05, lambda r: r.choice([0.0, 0.01, 0.05, 0.1]))
        # Force uniform routing distribution in early training steps.
        _hparam('router_uniform_until_step', 0, lambda r: r.choice([0, 500, 1000]))
        # Freeze explicit router parameters for the first steps, then unfreeze.
        _hparam('freeze_router_steps', 0, lambda r: r.choice([0, 500, 1000]))
        # Label smoothing for CE on source domains; useful against late memorization.
        _hparam('label_smoothing', 0.0, lambda r: r.choice([0.0, 0.05, 0.1]))
        # Dropout inside each expert MLP (DeepExpertMoE and ExpertChoiceMoE).
        _hparam('moe_expert_dropout', 0.0, lambda r: r.choice([0.0, 0.1, 0.2, 0.3]))
        # Number of hidden layers per expert: 1 = standard (tutel ffn), >1 = deep expert
        _hparam('student_expert_num_hidden_layers', 1, lambda r: r.choice([1, 2, 3]))
        # Backbone width pruning ratio: 0 = no pruning, 0.4 = reduce embed_dim by 40%
        # embed_dim is rounded to the nearest multiple of num_heads after pruning.
        # Requires student_mlp_ratio=4.0 to load pretrained dense-block FFN weights.
        _hparam('student_backbone_prune_ratio', 0.0, lambda r: r.choice([0.0, 0.2, 0.4]))

        # Depth pruning ratio: 0 = no pruning, 0.33 = drop ~4 blocks from 12.
        # Middle blocks are dropped first (most redundant in ViT).
        # First block, last block, and MoE blocks are always protected.
        # Pretrained weights from kept blocks are remapped to consecutive indices.
        _hparam('student_depth_prune_ratio', 0.0, lambda r: r.choice([0.0, 0.17, 0.33]))

        # Head pruning: reduce number of attention heads (keeps head_dim fixed).
        # e.g. deit_small 6 heads → 4 heads: embed_dim 384→256, head_dim stays 64.
        # Pretrained QKV/proj weights are projected to the smaller embed_dim.
        # -1 = no head pruning (default). Use a positive int to enable.
        _hparam('student_num_heads', -1, lambda r: r.choice([-1, 4, 3]))

        # Token Merging (ToMe): number of tokens to merge after each block (0=off).
        # Blocks 0-3 are exempt; merging starts from block 4.
        # 197 tokens; r=8 per block → ~197-(depth-4)*8 tokens reach the head.
        # No retraining required — can be added post-hoc.
        _hparam('student_tome_r', 0, lambda r: r.choice([0, 4, 8, 16]))

        # Pretrained backbone loading switches.
        # Set student_pretrained=False to train student fully from scratch.
        _hparam('student_pretrained', True, lambda r: r.choice([True, False]))
        # Scratch-training optimizer settings (used only when student_pretrained=False).
        _hparam('student_scratch_lr', 3e-4, lambda r: r.choice([2e-4, 3e-4, 5e-4]))
        _hparam('student_scratch_weight_decay', 5e-2, lambda r: r.choice([1e-2, 5e-2]))
        _hparam('student_scratch_warmup_steps', 1000, lambda r: r.choice([500, 1000, 1500]))
        _hparam('student_scratch_grad_clip', 1.0, lambda r: r.choice([0.5, 1.0, 2.0]))

        # Expert initialisation from pretrained FFN weights.
        # When True, each expert's fc1/fc2 are copied from the corresponding
        # pretrained dense-block FFN + small Gaussian noise (noise_std).
        # Strongly recommended when using many experts (>= 8) to avoid cold-start.
        _hparam('student_expert_init_from_pretrained', False, lambda r: True)
        _hparam('student_expert_init_noise', 0.01, lambda r: r.choice([0.005, 0.01, 0.02]))

        # Cross-layer routing: MoE blocks receive the previous block's output as an
        # additional routing signal (blended via a learned gate initialised near 0).
        # This gives the router multi-depth context without changing expert dimension.
        _hparam('student_cross_layer_routing', False, lambda r: r.choice([False, True]))
        _hparam('student_expert_history_depth', 1, lambda r: r.choice([1, 2, 3]))
        _hparam('student_moe_layer_positions', None, lambda r: [None, [1, 3], [2, 4], [8, 10]][r.randint(4)])

        # ── Domain-generalisation penalties ──────────────────────────────────────
        # dg_loss   : 'none' | 'vrex' | 'irm' | 'fishr'
        #   'vrex'  penalises variance of per-env CE (V-Rex, Krueger et al. 2021).
        #            loss = mean(CE_envs) + vrex_lambda * var(CE_envs)
        #            Effect: forces similar loss across source domains.
        #   'irm'   penalises squared gradient of per-env CE w.r.t. a dummy
        #            scalar multiplier (IRM v1, Arjovsky et al. 2019).
        #            Effect: forces an invariant (domain-agnostic) classifier.
        # dg_anneal_steps: steps before DG penalty is switched on (pure-CE warm-up).
        _hparam('dg_loss', 'none', lambda r: r.choice(['none', 'vrex', 'irm', 'fishr']))
        _hparam('vrex_lambda', 1.0, lambda r: 10 ** r.uniform(-1, 1))
        _hparam('irm_lambda', 1.0, lambda r: 10 ** r.uniform(-1, 2))
        _hparam('fishr_lambda', 0.5, lambda r: 10 ** r.uniform(-1, 1))
        _hparam('coral_lambda', 1.0, lambda r: 10 ** r.uniform(-1, 1))
        _hparam('dg_anneal_steps', 500, lambda r: r.choice([0, 500, 1000]))
        # Optional linear ramp after anneal: effective_lambda(t) = lambda * ramp(t),
        # where ramp(t) grows from 0->1 over dg_lambda_ramp_steps.
        _hparam('dg_lambda_ramp_steps', 0, lambda r: r.choice([0, 500, 1000, 2000, 5000]))
        # Optional normalized VREx term: var(loss_env) / (mean(loss_env) + eps).
        _hparam('dg_vrex_normalize', False, lambda r: r.choice([False, True]))

        # Router entropy regularisation:
        # maximises token/expert assignment entropy to discourage early collapse.
        _hparam('router_entropy_weight', 0.0, lambda r: r.choice([0.0, 0.01, 0.05]))
        # Router diversity regularisation:
        # penalises expert centroid similarity to discourage collapse.
        _hparam('router_diversity_weight', 0.0, lambda r: r.choice([0.0, 0.01, 0.02, 0.05]))
        # Domain routing alignment: penalise variance of per-expert utilisation
        # across source environments to prevent domain-specific expert routing.
        _hparam('router_domain_align_weight', 0.0, lambda r: r.choice([0.0, 0.02, 0.05, 0.1]))
        # Cross-domain mixup over minibatches from different source domains.
        _hparam('cross_domain_mixup_alpha', 0.0, lambda r: r.choice([0.0, 0.2, 0.4]))

        # ── Learning-rate schedule (GMOE) ───────────────────────────────────────
        # lr_schedule:
        #   - 'none'  : constant LR after warmup
        #   - 'cosine': cosine decay from base LR to lr * lr_min_ratio
        #   - 'step'  : step decay with lr_gamma every lr_step_size steps
        _hparam('lr_schedule', 'cosine', lambda r: r.choice(['none', 'cosine', 'step']))
        _hparam('lr_warmup_steps', 500, lambda r: r.choice([0, 200, 500, 1000]))
        _hparam('lr_warmup_start_ratio', 0.1, lambda r: r.choice([0.0, 0.05, 0.1, 0.2]))
        # lr_total_steps is auto-filled by train.py from --steps when available.
        _hparam('lr_total_steps', 20000, lambda r: r.choice([10000, 15000, 20000]))
        _hparam('lr_min_ratio', 0.05, lambda r: r.choice([0.0, 0.01, 0.05, 0.1]))
        _hparam('lr_step_size', 5000, lambda r: r.choice([3000, 5000, 8000]))
        _hparam('lr_gamma', 0.5, lambda r: r.choice([0.1, 0.3, 0.5, 0.8]))

        _hparam('use_kd', True, lambda r: True)
        _hparam('kd_alpha', 0.7, lambda r: r.uniform(0.5, 0.8))
        _hparam('kd_temperature', 3.0, lambda r: r.choice([2.0, 3.0, 4.0]))
        _hparam('kd_start_step', 0, lambda r: r.choice([0, 500, 1000, 2000]))
        _hparam('kd_end_step', -1, lambda r: r.choice([-1]))
        _hparam(
            'teacher_arch',
            'deit_small_patch16_224',
            lambda r: r.choice(['deit_small_patch16_224', 'deit_small_patch16_224_depth8'])
        )
        _hparam('teacher_num_experts', 12, lambda r: r.choice([12]))
        _hparam('teacher_mlp_ratio', 4.0, lambda r: r.choice([4.0]))
        _hparam('teacher_moe_mlp_ratio', 4.0, lambda r: r.choice([4.0]))
        _hparam('teacher_drop_path_rate', 0.1, lambda r: r.choice([0.1]))
        _hparam('teacher_pretrained', True, lambda r: r.choice([True, False]))
        _hparam('teacher_ckpt_path', '', lambda r: '')

        if dataset == 'VLCS':
            _hparam('lr', 3e-5, lambda r: 10 ** r.uniform(-4.5, -2.5))
            _hparam('resnet_dropout', 0.5, lambda r: r.choice([0., 0.1, 0.5]))
            _hparam('weight_decay', 1e-6, lambda r: 0.)

        if dataset == 'PACS':
            _hparam('lr', 3e-5, lambda r: 10 ** r.uniform(-4.5, -2.5))
            _hparam('resnet_dropout', 0.0, lambda r: r.choice([0., 0.1, 0.5]))
            _hparam('weight_decay', 1e-6, lambda r: 0.)

        if dataset == 'OfficeHome':
            _hparam('lr', 1e-5, lambda r: 10 ** r.uniform(-4.5, -2.5))
            _hparam('resnet_dropout', 0.1, lambda r: r.choice([0., 0.1, 0.5]))
            _hparam('weight_decay', 1e-6, lambda r: 0.)

        if dataset == 'TerraIncognita':
            _hparam('lr', 5e-5, lambda r: 10 ** r.uniform(-4.5, -2.5))
            _hparam('resnet_dropout', 0.0, lambda r: r.choice([0., 0.1, 0.5]))
            _hparam('weight_decay', 1e-4, lambda r: 0.)

        if dataset == 'DomainNet':
            _hparam('lr', 5e-5, lambda r: 10 ** r.uniform(-4.5, -2.5))
            _hparam('resnet_dropout', 0.1, lambda r: r.choice([0., 0.1, 0.5]))
            _hparam('weight_decay', 0, lambda r: 0.)

        if dataset == 'CUB':
            _hparam('lr', 5e-5, lambda r: 10 ** r.uniform(-4.5, -2.5))
            _hparam('resnet_dropout', 0.1, lambda r: r.choice([0., 0.1, 0.5]))
            _hparam('weight_decay', 0, lambda r: 0.)

    return hparams


def default_hparams(algorithm, dataset):
    return {a: b for a, (b, c) in _hparams(algorithm, dataset, 0).items()}


def random_hparams(algorithm, dataset, seed):
    return {a: c for a, (b, c) in _hparams(algorithm, dataset, seed).items()}

