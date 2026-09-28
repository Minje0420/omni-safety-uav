_base_ = './rtmdet_tiny_youtube_gdd_fisheye.py'

# Independent small-object candidate.  The stable runtime uses P3/P4/P5
# (strides 8/16/32); this experiment also exposes CSPNeXt stage P2 and adds a
# stride-4 prediction level while retaining the 640x640 runtime input.
model = dict(
    backbone=dict(out_indices=(1, 2, 3, 4)),
    neck=dict(in_channels=[48, 96, 192, 384]),
    bbox_head=dict(
        anchor_generator=dict(
            type='MlvlPointGenerator', offset=0, strides=[4, 8, 16, 32])))

work_dir = 'models/experiments/rtmdet_tiny_youtube_gdd_fisheye_p2'

train_cfg = dict(
    max_epochs=100,
    val_interval=5,
    dynamic_intervals=[(80, 1)])

train_pipeline_stage2 = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomResize',
        scale=(640, 640),
        ratio_range=(0.5, 2.0),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=(640, 640)),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='PackDetInputs'),
]

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49),
    dict(
        type='PipelineSwitchHook',
        switch_epoch=80,
        switch_pipeline=train_pipeline_stage2),
]

default_hooks = dict(
    checkpoint=dict(interval=5, max_keep_ckpts=3, save_best='coco/bbox_mAP'))
