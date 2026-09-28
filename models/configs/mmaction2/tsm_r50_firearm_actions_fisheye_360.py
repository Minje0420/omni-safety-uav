_base_ = './tsm_r50_firearm_actions.py'

custom_imports = dict(
    imports=['omni_safety.mmaction_transforms'],
    allow_failed_imports=False)

# Fine-tune the established temporal model instead of changing the deployed
# checkpoint in place. Promotion is allowed only after the eight-band held-out
# comparison shows a benefit without a perspective regression.
load_from = 'models/trained/tsm_r50_firearm_actions/best.pth'

train_pipeline = [
    dict(type='DecordInit', io_backend='disk'),
    dict(type='SampleFrames', clip_len=1, frame_interval=1, num_clips=8),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(256, 256), keep_ratio=False),
    dict(
        type='SyntheticEquidistantFisheye',
        half_fov_degrees=(68.0, 84.0),
        azimuth_degrees=(0.0, 360.0),
        probability=1.0),
    dict(type='RandomCrop', size=224),
    dict(type='Flip', flip_ratio=0.5),
    dict(type='FormatShape', input_format='NCHW'),
    dict(type='PackActionInputs')]

# Fixed validation view is used only for checkpoint selection. Final evidence
# evaluates every held-out clip independently in all eight 45-degree bands.
evaluation_pipeline = [
    dict(type='DecordInit', io_backend='disk'),
    dict(
        type='SampleFrames',
        clip_len=1,
        frame_interval=1,
        num_clips=8,
        test_mode=True),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(256, 256), keep_ratio=False),
    dict(
        type='SyntheticEquidistantFisheye',
        half_fov_degrees=76.0,
        azimuth_degrees=0.0,
        probability=1.0),
    dict(type='CenterCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCHW'),
    dict(type='PackActionInputs')]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(pipeline=evaluation_pipeline))
test_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    dataset=dict(pipeline=evaluation_pipeline, test_mode=True))

optim_wrapper = dict(optimizer=dict(lr=0.002))
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, by_epoch=True, begin=0, end=3),
    dict(
        type='MultiStepLR',
        by_epoch=True,
        begin=0,
        end=30,
        milestones=[20, 27],
        gamma=0.1)]
train_cfg = dict(max_epochs=30, val_interval=1)
default_hooks = dict(
    checkpoint=dict(interval=2, max_keep_ckpts=3, save_best='auto'))
work_dir = 'models/experiments/tsm_r50_firearm_actions_fisheye_360'
