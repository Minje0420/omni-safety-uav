_base_ = '../../../external/vendor/mmaction2/configs/recognition/tsm/tsm_imagenet-pretrained-r50_8xb16-1x1x8-50e_kinetics400-rgb.py'

dataset_type = 'VideoDataset'
data_root = ''

model = dict(
    # The inherited ResNetTSM defaults to loading a separate 2D backbone.
    # This run restores the complete Kinetics-400 TSM model through load_from,
    # so disable that extra initialization instead of passing None as a path.
    backbone=dict(pretrained=None, pretrained2d=False),
    cls_head=dict(num_classes=5))
load_from = 'models/pretrained/tsm_r50_kinetics400.pth'

# Runtime uses person crops already decoded in memory. Keeping this pipeline in
# the same inherited config prevents temporary videos and makes latency bounded.
test_pipeline = [
    dict(
        type='SampleFrames',
        clip_len=1,
        frame_interval=1,
        num_clips=8,
        test_mode=True),
    dict(type='ArrayDecode'),
    dict(type='Resize', scale=(-1, 256)),
    dict(type='CenterCrop', crop_size=224),
    dict(type='FormatShape', input_format='NCHW'),
    dict(type='PackActionInputs')]

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    dataset=dict(
        type=dataset_type,
        ann_file='data/processed/firearm_actions_v2/mmaction/train.txt',
        data_prefix=dict(video=data_root)))
val_dataloader = dict(
    batch_size=4,
    num_workers=4,
    dataset=dict(
        type=dataset_type,
        ann_file='data/processed/firearm_actions_v2/mmaction/validation.txt',
        data_prefix=dict(video=data_root)))
test_dataloader = dict(
    dataset=dict(
        type=dataset_type,
        ann_file='data/processed/firearm_actions_v2/mmaction/test.txt',
        data_prefix=dict(video=data_root)))

train_cfg = dict(max_epochs=50, val_interval=1)
default_hooks = dict(
    checkpoint=dict(interval=2, max_keep_ckpts=3, save_best='auto'))
work_dir = 'models/trained/tsm_r50_firearm_actions'
