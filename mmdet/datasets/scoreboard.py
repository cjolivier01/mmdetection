# Copyright (c) OpenMMLab. All rights reserved.
from mmdet.registry import DATASETS

from .coco import CocoDataset


@DATASETS.register_module()
class CocoScoreboardDataset(CocoDataset):
    """Arena scoreboards on stitched hockey rink panoramas, as COCO segmentation.

    Built by ``openmm/scoreboard/build_scoreboard_dataset.py`` from the
    quadrilaterals operators drew in HockeyMON's browser scoreboard selector, so
    every image carries exactly one instance: the board for that game.

    The single class makes this the same shape of problem as
    ``CocoIceRinkDataset``, but the object is tiny rather than dominant -- a
    board covers well under 1% of a panorama -- so the useful signal is where it
    sits in the arena, not how much of the frame it fills.
    """

    METAINFO = {
        "classes": ("Scoreboard",),
        "palette": [(250, 170, 30)],
    }
