_base_ = '../../../external/vendor/mmaction2/configs/recognition/tsn/tsn_imagenet-pretrained-r50_8xb32-1x1x3-100e_kinetics400-rgb.py'

dataset_type = 'VideoDataset'
data_root = ''

# A controlled single-frame baseline: the architecture sees exactly one
# randomly sampled frame during training and one deterministic center frame
# during validation/test. The Kinetics-400 TSN checkpoint keeps pretraining
# strength comparable to the deployed Kinetics-400 TSM temporal model.
model = dict(
    backbone=dict(pretrained=None),
    cls_head=dict(num_classes=5))
load_from = 'models/pretrained/tsn_r50_kinetics400.pth'

train_pipeline = [
    dict(type='DecordInit', io_backend='disk'),
    dict(type='SampleFrames', clip_len=1, frame_interval=1, num_clips=1),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(
        type='MultiScaleCrop',
        input_size=224,
        scales=(1, 0.875, 0.75, 0.66),
        random_crop=False,
        max_wh_scale_gap=1),
    dict(type='Resize', scale=(224, 224), keep_ratio=False),
    dict(type='Flip', flip_ratio=0.5),
    dict(type='FormatShape', input_format='NCHW'),
    dict(type='PackActionInputs')]

evaluation_pipeline = [
    dict(type='DecordInit', io_backend='disk'),
    dict(
        type='SampleFrames',
        clip_len=1,
        frame_interval=1,
        num_clips=1,
        test_mode=True),
    dict(type='DecordDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='CenterCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCHW'),
    dict(type='PackActionInputs')]

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        ann_file='data/processed/firearm_actions_v2/mmaction/train.txt',
        data_prefix=dict(video=data_root),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file='data/processed/firearm_actions_v2/mmaction/validation.txt',
        data_prefix=dict(video=data_root),
        pipeline=evaluation_pipeline,
        test_mode=True))
test_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file='data/processed/firearm_actions_v2/mmaction/test.txt',
        data_prefix=dict(video=data_root),
        pipeline=evaluation_pipeline,
        test_mode=True))

train_cfg = dict(max_epochs=50, val_interval=1)
default_hooks = dict(
    checkpoint=dict(interval=2, max_keep_ckpts=3, save_best='auto'))
work_dir = 'models/experiments/tsn_r50_firearm_actions_single_frame'
