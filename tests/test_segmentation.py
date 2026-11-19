"""Tests for step 1.4: label mapping and own-body detection."""

import numpy as np

from ski_paths.perception.segmentation import map_model_labels, mark_own_body
from ski_paths.schemas import SceneClass, SceneMask


def test_map_model_labels_uses_table_and_defaults_to_other():
    names = ["snow", "sky", "tree-merged", "banana"]
    model_labels = np.array([[0, 1], [2, 3]])
    result = map_model_labels(model_labels, names)
    assert result.tolist() == [[SceneClass.SNOW, SceneClass.SKY], [SceneClass.TREE, SceneClass.OTHER]]


def test_mark_own_body_finds_static_region_at_bottom():
    """Skis sit still at the bottom of every frame; a still object at the top is not the skier."""
    height, width = 20, 10
    masks = []
    for i in range(10):
        labels = np.full((height, width), SceneClass.SNOW, dtype=np.uint8)
        labels[-3:, 4:6] = SceneClass.OTHER  # Skis: same place every frame
        labels[:3, 0:2] = SceneClass.TREE  # A distant tree that also happens not to move
        labels[10, i] = SceneClass.TREE  # Something moving across the middle
        masks.append(SceneMask(labels=labels))

    mark_own_body(masks)

    for mask in masks:
        assert (mask.labels[-3:, 4:6] == SceneClass.OWN_BODY).all(), "Skis at the bottom should become OWN_BODY"
        assert (mask.labels[:3, 0:2] == SceneClass.TREE).all(), "Only the bottom band should be searched"
