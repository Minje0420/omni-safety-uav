_base_ = './tsm_r50_firearm_actions.py'

# File-backed evaluation equivalent to the in-memory runtime action pipeline:
# eight frames, one center crop, and no TenCrop test-time augmentation. This is
# used only to calibrate/check the action evidence consumed by RiskFusion.
runtime_file_pipeline = [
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

test_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    dataset=dict(pipeline=runtime_file_pipeline, test_mode=True))
