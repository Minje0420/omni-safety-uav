_base_ = './rtmdet_tiny_youtube_gdd.py'

# Deterministic fisheye data with uniform optical-axis rotation across the
# eight 45-degree underbody-camera azimuth bands.
train_dataloader = dict(
    dataset=dict(
        ann_file='data/derived/youtube_gdd_fisheye_360/coco/train.json',
        data_prefix=dict(img='')))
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

work_dir = 'models/trained/rtmdet_tiny_youtube_gdd_fisheye_360'
