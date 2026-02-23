# ================================================================
# Mask2Former Swin-L for LandCover Dataset (LC_set1)
# 384x384 training, ArcGIS-style loss functions, oversample rare class 3
# ================================================================

_base_ = []

default_scope = 'mmseg'

###############################################################################
# Dataset settings
###############################################################################

dataset_type = 'BaseSegDataset'
data_root = '/home/ek-ai-2025/Projects/LandCover/trainingdata/LC_set1'
rare_list = data_root + 'rare_class3.txt'   # contains filenames with class-3 pixels

classes = (
    'background',
    'building',
    'road',
    'parking',
    'tree',
    'forest',
    'cultivated land',
    'grass',
    'water',
    'barren',
    'others'
)

palette = [
    [0, 0, 0],
    [255, 0, 0],
    [133, 133, 133],
    [255, 0, 192],
    [0, 180, 0],
    [34, 139, 34],
    [255, 193, 37],
    [128, 236, 104],
    [0, 0, 255],
    [128, 0, 0],
    [255, 255, 255]
]

crop_size = (384, 384)

# ----------- Train Pipeline (modified from original Cityscapes pipeline) ----------
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

# ----------- Test Pipeline --------------------------------------------------------
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

###############################################################################
# Model architecture (Swin-L + Mask2Former)
# Original structure preserved, only num_classes & losses edited.
###############################################################################

num_classes = 11  # background + 10 classes

model = dict(
    type='EncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        pad_val=0,
        seg_pad_val=255,
        bgr_to_rgb=True,
        size=crop_size,
        test_cfg=dict(size_divisor=32)
    ),
    backbone=dict(
        type='SwinTransformer',
        pretrain_img_size=384,
        embed_dims=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        window_size=12,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.3,
        patch_norm=True,
        out_indices=(0, 1, 2, 3),
        with_cp=False,
        frozen_stages=-1,
        init_cfg=dict(
            type='Pretrained',
            checkpoint='/home/ek-ai-2025/Projects/LandCover/mask2former/mask2former_swin-l-in22k-384x384-pre_8xb2-90k_cityscapes-512x1024_20221202_141901-28ad20f1.pth'
        ),
    ),
    decode_head=dict(
        type='Mask2FormerHead',
        in_channels=[192, 384, 768, 1536],
        strides=[4, 8, 16, 32],
        feat_channels=256,
        out_channels=256,
        num_classes=num_classes,
        num_queries=100,
        num_transformer_feat_level=3,
        align_corners=False,
        # loss functions (ArcGIS + Mask2Former style)
        loss_cls=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=2.0,
            reduction='mean',
            class_weight=[1.0] * num_classes + [0.1],
        ),
        loss_mask=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=True,
            reduction='mean',
            loss_weight=5.0
        ),
        loss_dice=dict(
            type='mmdet.DiceLoss',
            use_sigmoid=True,
            activate=True,
            reduction='mean',
            naive_dice=True,
            eps=1.0,
            loss_weight=5.0
        ),
        # Hungarian attention with same weights as ArcGIS Mask2Former
        train_cfg=dict(
            num_points=12544,
            oversample_ratio=3.0,
            importance_sample_ratio=0.75,
            assigner=dict(
                type='mmdet.HungarianAssigner',
                match_costs=[
                    dict(type='mmdet.ClassificationCost', weight=2.0),
                    dict(type='mmdet.CrossEntropyLossCost', weight=5.0, use_sigmoid=True),
                    dict(type='mmdet.DiceCost', weight=5.0, pred_act=True, eps=1.0),
                ]
            ),
            sampler=dict(type='mmdet.MaskPseudoSampler')
        ),
        # Pixel decoder and transformer decoder unchanged from original config
        pixel_decoder=dict(
            type='mmdet.MSDeformAttnPixelDecoder',
            num_outs=3,
            norm_cfg=dict(type='GN', num_groups=32),
            act_cfg=dict(type='ReLU'),
            encoder=dict(
                num_layers=6,
                layer_cfg=dict(
                    self_attn_cfg=dict(
                        embed_dims=256,
                        num_heads=8,
                        num_levels=3,
                        num_points=4,
                        batch_first=True,
                        init_cfg=None
                    ),
                    ffn_cfg=dict(
                        embed_dims=256,
                        feedforward_channels=1024,
                        num_fcs=2,
                        ffn_drop=0.0,
                        act_cfg=dict(type='ReLU', inplace=True)
                    )
                )
            ),
            positional_encoding=dict(num_feats=128, normalize=True)
        ),
        positional_encoding=dict(num_feats=128, normalize=True),
        transformer_decoder=dict(
    return_intermediate=True,
    num_layers=9,
    layer_cfg=dict(
        self_attn_cfg=dict(
            embed_dims=256,
            num_heads=8,
            dropout=0.0,
            batch_first=True
        ),
        cross_attn_cfg=dict(
            embed_dims=256,
            num_heads=8,
            dropout=0.0,
            batch_first=True
        ),
        ffn_cfg=dict(
            embed_dims=256,
            feedforward_channels=2048,
            num_fcs=2,
            ffn_drop=0.0,
            act_cfg=dict(type='ReLU', inplace=True)
        )
    )
)
    ),
    train_cfg=dict(),
    test_cfg=dict(mode='whole')
)

###############################################################################
# Dataloader — ConcatDataset (Option A)
# rare_dataset (times=5) + full_dataset
###############################################################################

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='ConcatDataset',
        datasets=[
            dict(
                type='RepeatDataset',
                times=5,
                dataset=dict(
                    type='BaseSegDataset',
                    data_root=data_root,
                    img_suffix='.png',
                    seg_map_suffix='.png',
                    data_prefix=dict(
                        img_path='img_dir/train',
                        seg_map_path='ann_dir/train'
                    ),
                    ann_file='rare_class3.txt',
                    pipeline=train_pipeline,
                    metainfo=dict(
                        classes=classes,
                        palette=palette
                    )
                )
            ),
            dict(
                type='BaseSegDataset',
                data_root=data_root,
                img_suffix='.png',
                seg_map_suffix='.png',
                data_prefix=dict(
                    img_path='img_dir/train',
                    seg_map_path='ann_dir/train'
                ),
                pipeline=train_pipeline,
                metainfo=dict(
                    classes=classes,
                    palette=palette
                )
            )
        ]
    )
)

###############################################################################
# Validation + Test Dataloaders (no oversampling)
###############################################################################

val_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='BaseSegDataset',
        data_root=data_root,
        img_suffix='.png',
        seg_map_suffix='.png',
        data_prefix=dict(
            img_path='img_dir/val',
            seg_map_path='ann_dir/val'
        ),
        pipeline=test_pipeline,
        metainfo=dict(
            classes=classes,
            palette=palette
        )
    )
)

test_dataloader = val_dataloader

###############################################################################
# Evaluation
###############################################################################
val_evaluator = dict(type='IoUMetric',
                     prefix='val',
                     iou_metrics=['mIoU', 'mDice'],
                     classwise=True
                     )

test_evaluator = val_evaluator

###############################################################################
# Optimizer, scheduler, runtime (kept from original)
###############################################################################
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0002, betas=(0.9, 0.999), weight_decay=0.05),
    clip_grad=dict(max_norm=0.01, norm_type=2),
)

param_scheduler = [
                    dict(type='PolyLR',
                         eta_min=0.0,
                         power=0.9,
                         begin=0,
                         end=500000,
                         by_epoch=False
                         )
                    ]

train_cfg = dict(type='IterBasedTrainLoop', max_iters=500000, val_interval=5000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

###############################################################################
# Hooks, logging, misc
###############################################################################
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=5000, save_best='val/mIoU'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook')
)

vis_backends = [dict(type='LocalVisBackend'), dict(type='TensorboardVisBackend')]
visualizer = dict(type='SegLocalVisualizer', vis_backends=vis_backends, name='visualizer')

log_processor = dict(type='LogProcessor', by_epoch=False)
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl')
)

work_dir = '/home/ek-ai-2025/Projects/LandCover/model'
load_from = None
resume = False
log_level = 'INFO'

