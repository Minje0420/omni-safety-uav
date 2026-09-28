_base_ = './rtmdet_tiny_youtube_gdd.py'

# Use with either the perspective-trained or fisheye-trained checkpoint to
# measure domain transfer on deterministic derived validation/test copies.
val_dataloader = dict(
    dataset=dict(
        ann_file='data/derived/youtube_gdd_fisheye_360/coco/validation.json',
        data_prefix=dict(img='')))
test_dataloader = dict(
    dataset=dict(
        ann_file='data/derived/youtube_gdd_fisheye_360/coco/test.json',
        data_prefix=dict(img='')))
val_evaluator = dict(
    ann_file='data/derived/youtube_gdd_fisheye_360/coco/validation.json')
test_evaluator = dict(
    ann_file='data/derived/youtube_gdd_fisheye_360/coco/test.json')
