_base_ = './rtmdet_tiny_youtube_gdd_fisheye.py'

# Independent high-resolution candidate.  It starts from the stable 640 model,
# writes to a separate experiment directory, and is promoted only after a
# held-out comparison shows an improvement.
load_from = 'models/trained/rtmdet_tiny_youtube_gdd_fisheye_360/best.pth'
work_dir = 'models/experiments/rtmdet_tiny_youtube_gdd_fisheye_960_finetune'

image_size = (960, 960)

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='CachedMosaic',
        img_scale=image_size,
        pad_val=114.0,
        max_cached_images=20,
        random_pop=False),
    dict(
        type='RandomResize',
        scale=(1920, 1920),
        ratio_range=(0.5, 2.0),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=image_size),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Pad', size=image_size, pad_val=dict(img=(114, 114, 114))),
    dict(
        type='CachedMixUp',
        img_scale=image_size,
        ratio_range=(1.0, 1.0),
        max_cached_images=10,
        random_pop=False,
        pad_val=(114, 114, 114),
        prob=0.5),
    dict(type='PackDetInputs'),
]

train_pipeline_stage2 = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomResize',
        scale=image_size,
        ratio_range=(0.5, 2.0),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=image_size),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Pad', size=image_size, pad_val=dict(img=(114, 114, 114))),
    dict(type='PackDetInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=image_size, keep_ratio=True),
    dict(type='Pad', size=image_size, pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor')),
]

train_dataloader = dict(
    batch_size=8,
    dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=4,
    dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=4,
    dataset=dict(pipeline=test_pipeline))

train_cfg = dict(
    max_epochs=30,
    val_interval=5,
    dynamic_intervals=[(20, 1)])
optim_wrapper = dict(optimizer=dict(lr=0.000125))
param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        eta_min=0.00001,
        begin=0,
        end=30,
        T_max=30,
        by_epoch=True),
]
auto_scale_lr = dict(enable=False, base_batch_size=8)
default_hooks = dict(
    checkpoint=dict(interval=5, max_keep_ckpts=3, save_best='coco/bbox_mAP'))
custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49),
    dict(
        type='PipelineSwitchHook',
        switch_epoch=20,
        switch_pipeline=train_pipeline_stage2),
]
