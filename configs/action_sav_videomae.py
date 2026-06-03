model = dict(
    type='Recognizer3D',
    backbone=dict(
        type='VisionTransformer',
        img_size=224,
        patch_size=16,
        embed_dims=768,
        depth=12,
        num_heads=12,
    ),
    cls_head=dict(type='TimeSformerHead', num_classes=7, in_channels=768),
)

dataset_type = 'VideoDataset'
data_root = 'data/sav/videos/'
ann_file_train = 'data/classroom_format/splits/sav_train.txt'
ann_file_val = 'data/classroom_format/splits/sav_val.txt'

train_dataloader = dict(
    batch_size=4,
    num_workers=2,
    dataset=dict(type=dataset_type, ann_file=ann_file_train, data_prefix=dict(video=data_root)),
)
val_dataloader = dict(
    batch_size=4,
    num_workers=2,
    dataset=dict(type=dataset_type, ann_file=ann_file_val, data_prefix=dict(video=data_root), test_mode=True),
)
test_dataloader = val_dataloader

val_evaluator = dict(type='AccMetric')
test_evaluator = val_evaluator
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=1, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
optim_wrapper = dict(optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.05))

default_scope = 'mmaction'
