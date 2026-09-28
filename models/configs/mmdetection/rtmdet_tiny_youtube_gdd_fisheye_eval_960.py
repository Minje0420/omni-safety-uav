_base_ = './rtmdet_tiny_youtube_gdd_fisheye_eval.py'

# Evaluation-only high-resolution ablation for small/medium underbody-fisheye
# objects.  It reuses the stable 640-trained checkpoint and never changes a
# training work directory or promoted runtime artifact.
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(960, 960), keep_ratio=True),
    dict(type='Pad', size=(960, 960), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor')),
]

val_dataloader = dict(
    batch_size=4,
    dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=4,
    dataset=dict(pipeline=test_pipeline))
