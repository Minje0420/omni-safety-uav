_base_ = './tsm_r50_firearm_actions.py'

custom_imports = dict(
    imports=['omni_safety.mmaction_transforms'],
    allow_failed_imports=False)

# Conservative replay fine-tune: retain half of the established perspective
# distribution and expose the other half to one temporally consistent fisheye
# transform. This is an experiment checkpoint and never replaces runtime in
# place; promotion still requires all offline safety gates to pass.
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
        probability=0.5),
    dict(type='RandomCrop', size=224),
    dict(type='Flip', flip_ratio=0.5),
    dict(type='FormatShape', input_format='NCHW'),
    dict(type='PackActionInputs')]

# Checkpoint selection protects the original runtime domain. The selected
# checkpoint is subsequently evaluated on all eight synthetic-fisheye views.
perspective_evaluation_pipeline = [
    dict(type='DecordInit', io_backend='disk'),
    dict(
        type='SampleFrames',
        clip_len=1,
        frame_interval=1,
        num_clips=8,
        test_mode=True),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='CenterCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCHW'),
    dict(type='PackActionInputs')]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(pipeline=perspective_evaluation_pipeline))
test_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    dataset=dict(pipeline=perspective_evaluation_pipeline, test_mode=True))

optim_wrapper = dict(optimizer=dict(lr=0.0002))
param_scheduler = [
    dict(
        type='MultiStepLR',
        by_epoch=True,
        begin=0,
        end=12,
        milestones=[8, 11],
        gamma=0.1)]
train_cfg = dict(max_epochs=12, val_interval=1)
default_hooks = dict(
    checkpoint=dict(interval=1, max_keep_ckpts=4, save_best='auto'))
work_dir = 'models/experiments/tsm_r50_firearm_actions_mixed_fisheye'
