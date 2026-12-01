# Mask2Former instance segmentation of arena scoreboards on stitched hockey
# rink panoramas. Companion to configs/mask2former_ice_rink/ (one dominant
# instance) and configs/mask2former_rink_landmarks/ (many painted features);
# here there is exactly one instance per image and it is tiny.
_base_ = ["../mask2former/mask2former_r50_8xb2-lsj-50e_coco-panoptic.py"]

num_things_classes = 1
num_stuff_classes = 0
num_classes = num_things_classes + num_stuff_classes

# One board per panorama. Keeping a few slots lets duplicate/competing
# hypotheses surface at inference instead of being silently suppressed, which
# is what we want when a caller has to decide whether to trust the prediction.
max_per_image = 10

# Panoramas are 2.2:1 to 3.5:1, so a square canvas would be mostly padding.
# build_scoreboard_dataset.py writes images already scaled to fit this box;
# a board lands at roughly 70x36 px, which is why nothing here downscales
# aggressively the way the COCO large-scale-jitter recipe does.
image_size = (768, 2048)  # (h, w)

batch_augments = [
    dict(
        type="BatchFixedSizePad",
        size=image_size,
        img_pad_value=0,
        pad_mask=True,
        mask_pad_value=0,
        pad_seg=False,
    )
]
data_preprocessor = dict(
    type="DetDataPreprocessor",
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_size_divisor=32,
    pad_mask=True,
    mask_pad_value=0,
    pad_seg=False,
    batch_augments=batch_augments,
)
model = dict(
    data_preprocessor=data_preprocessor,
    panoptic_head=dict(
        num_things_classes=num_things_classes,
        num_stuff_classes=num_stuff_classes,
        loss_cls=dict(class_weight=[1.0] * num_classes + [0.1]),
    ),
    panoptic_fusion_head=dict(
        num_things_classes=num_things_classes, num_stuff_classes=num_stuff_classes
    ),
    test_cfg=dict(
        panoptic_on=False,
        max_per_image=max_per_image,
    ),
)

# dataset settings
#
# What this model has to learn is *where in an arena* a scoreboard hangs --
# above the end boards, below the roof, away from the ice surface. That is a
# whole-panorama judgement, so unlike the two rink configs this pipeline never
# random-crops: a 1024x1024 crop of a 2048x768 panorama throws away exactly the
# context that separates a scoreboard from any other dark rectangle on a wall.
#
# Scale jitter therefore only ever shrinks (ratio_range tops out at 1.0). The
# COCO default of 0.1 would take a 70px board down to 7px, below what the
# mask head can resolve at all.
train_pipeline = [
    dict(type="LoadImageFromFile", to_float32=True, backend_args={{_base_.backend_args}}),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
    dict(type="RandomFlip", prob=0.5),
    dict(
        type="RandomResize",
        scale=image_size[::-1],
        ratio_range=(0.6, 1.0),
        resize_type="Resize",
        keep_ratio=True,
    ),
    # Rinks differ wildly in colour temperature and exposure, and a board is
    # read largely off its emissive LEDs, so photometric jitter is the single
    # most useful augmentation available on 94 images.
    dict(
        type="PhotoMetricDistortion",
        brightness_delta=48,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18,
    ),
    dict(type="FilterAnnotations", min_gt_bbox_wh=(1e-5, 1e-5), by_mask=True),
    dict(type="PackDetInputs"),
]

# Evaluate at the native canvas; the boards are small enough already.
test_pipeline = [
    dict(type="LoadImageFromFile", to_float32=True, backend_args={{_base_.backend_args}}),
    dict(type="Resize", scale=image_size[::-1], keep_ratio=True),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
    dict(
        type="PackDetInputs",
        meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    ),
]

dataset_type = "CocoScoreboardDataset"
data_root = "data/scoreboard/"

# Measured on a 24 GB 4090: 2048x768 at bs=2 reports 14.0 GB peak alloc and
# runs at 0.43 s/iter, so the full 20k schedule is about 2.5 hours.
batch_size = 2
train_dataloader = dict(
    sampler=dict(type="InfiniteSampler"),
    batch_size=batch_size,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="train/_annotations.coco.json",
        # _delete_ drops the panoptic base's `seg` prefix, which would otherwise
        # survive the dict merge and point at a COCO path that does not exist.
        data_prefix=dict(_delete_=True, img="train/"),
        pipeline=train_pipeline,
    ),
)
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="test/_annotations.coco.json",
        data_prefix=dict(_delete_=True, img="test/"),
        pipeline=test_pipeline,
    ),
)
val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="valid/_annotations.coco.json",
        data_prefix=dict(_delete_=True, img="valid/"),
        pipeline=test_pipeline,
    ),
)

val_evaluator = dict(
    _delete_=True,
    type="CocoMetric",
    ann_file=data_root + "valid/_annotations.coco.json",
    metric=["bbox", "segm"],
    classwise=True,
    format_only=False,
    backend_args={{_base_.backend_args}},
)
test_evaluator = dict(
    _delete_=True,
    type="CocoMetric",
    ann_file=data_root + "test/_annotations.coco.json",
    metric=["bbox", "segm"],
    classwise=True,
    format_only=False,
    backend_args={{_base_.backend_args}},
)

# 64 training images against the rink landmark model's 654, so the 120k
# iterations the other two configs use would be ~3700 epochs and pure
# memorisation.
#
# Measured: a first run at 20000 iterations peaked at val segm_mAP 0.526 on
# iteration 4000 and then declined steadily to 0.434 by the end -- the LR drops
# at 89%/96% never arrived in time to help. 8000 iterations (250 epochs) covers
# the useful part with headroom, and puts the first LR drop just past the
# observed peak. `save_best` still decides which checkpoint ships.
#
# Changing this invalidates an existing work_dir: train_scoreboard.sh resumes
# when one is present, and a run already past max_iters stops immediately. Use
# a fresh --work-dir after editing the schedule.
max_iters = 8000

param_scheduler = dict(
    type="MultiStepLR",
    begin=0,
    end=max_iters,
    by_epoch=False,
    milestones=[5000, 7000],
    gamma=0.1,
)

train_cfg = dict(
    type="IterBasedTrainLoop",
    max_iters=max_iters,
    val_interval=500,
    dynamic_intervals=None,
)

default_hooks = dict(
    checkpoint=dict(
        type="CheckpointHook",
        by_epoch=False,
        interval=1000,
        max_keep_ckpts=5,
        save_best="coco/segm_mAP",
        rule="greater",
    )
)

# Warm-start from COCO instance segmentation. The classification head is
# Linear(256, 81) there against Linear(256, 2) here; mmengine logs the size
# mismatch and leaves those two tensors randomly initialised, which is what we
# want. Every other weight, including the 100 query embeddings, loads.
load_from = "https://download.openmmlab.com/mmdetection/v3.0/mask2former/mask2former_r50_8xb2-lsj-50e_coco/mask2former_r50_8xb2-lsj-50e_coco_20220506_191028-41b088b6.pth"  # noqa

# Default setting for scaling LR automatically
#   - `enable` means enable scaling LR automatically
#       or not by default.
#   - `base_batch_size` = (8 GPUs) x (2 samples per GPU).
auto_scale_lr = dict(enable=True, base_batch_size=16)
