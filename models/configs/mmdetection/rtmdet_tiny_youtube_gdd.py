_base_ = '../../../external/vendor/mmdetection/configs/rtmdet/rtmdet_tiny_8xb32-300e_coco.py'

data_root = ''
metainfo = dict(classes=('person', 'gun'), palette=[(40, 180, 99), (220, 60, 60)])

model = dict(
    backbone=dict(
        init_cfg=dict(
            type='Pretrained',
            prefix='backbone.',
            checkpoint='models/pretrained/cspnext-tiny_imagenet_600e.pth')),
    bbox_head=dict(num_classes=2))

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        ann_file='data/processed/youtube_gdd/coco/train.json',
        data_prefix=dict(img=''),
        metainfo=metainfo))
val_dataloader = dict(
    batch_size=4,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        ann_file='data/processed/youtube_gdd/coco/validation.json',
        data_prefix=dict(img=''),
        metainfo=metainfo))
test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='data/processed/youtube_gdd/coco/test.json',
        data_prefix=dict(img=''),
        metainfo=metainfo))

val_evaluator = dict(ann_file='data/processed/youtube_gdd/coco/validation.json')
test_evaluator = dict(ann_file='data/processed/youtube_gdd/coco/test.json')

train_cfg = dict(max_epochs=100, val_interval=5)
default_hooks = dict(
    checkpoint=dict(interval=5, max_keep_ckpts=3, save_best='coco/bbox_mAP'))
# The inherited schedule targets 8 GPUs x 32 images. This project lowers the
# per-GPU batch size, so the remote runner enables this rule to scale LR to the
# actual world size instead of silently retaining the 256-image learning rate.
auto_scale_lr = dict(enable=False, base_batch_size=256)
work_dir = 'models/trained/rtmdet_tiny_youtube_gdd'
