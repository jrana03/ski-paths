"""Label each pixel as snow, obstacle, person and so on. Learning step 1.4.

The rest of the project only sees SceneClass, so models can be swapped here.

Label set choice: ADE20K (behind most SegFormer weights) has no "snow" class,
so the default model is Mask2Former trained on COCO panoptic, whose labels
include snow, sky, tree, rock and person.
"""

from __future__ import annotations

import numpy as np

from ..schemas import SceneClass, SceneMask

# Model label name -> SceneClass. Names are matched after lowercasing and
# removing "-merged" / "-other" suffixes used by COCO panoptic.
LABEL_TABLE = {
    "snow": SceneClass.SNOW,
    "sky": SceneClass.SKY,
    "tree": SceneClass.TREE,
    "rock": SceneClass.ROCK,
    "mountain": SceneClass.ROCK,
    "fence": SceneClass.FENCE_OR_POLE,
    "pole": SceneClass.FENCE_OR_POLE,
    "person": SceneClass.PERSON,
    "skis": SceneClass.OWN_BODY,
}


def _normalize_name(name: str) -> str:
    name = name.lower()
    for suffix in ("-merged", "-other", "-stuff"):
        name = name.removesuffix(suffix)
    return name


class SceneSegmenter:
    def __init__(self, config: dict):
        """Load the segmentation model onto the GPU if one is available."""
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        name = config["models"]["segmentation"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(name).to(self.device).eval()
        id2label = self.model.config.id2label
        self.label_names = [id2label[i] for i in range(len(id2label))]

    def predict(self, frame) -> SceneMask:
        """Return a SceneMask for a Frame."""
        import torch

        height, width = frame.image.shape[:2]
        inputs = self.processor(images=frame.image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        model_labels = self.processor.post_process_semantic_segmentation(outputs, target_sizes=[(height, width)])[0]
        return SceneMask(labels=map_model_labels(model_labels.cpu().numpy(), self.label_names))


def map_model_labels(model_labels, label_names: list[str]):
    """Translate the model's many classes into SceneClass values.

    Anything not in LABEL_TABLE becomes OTHER.
    """
    lookup = np.full(len(label_names), SceneClass.OTHER, dtype=np.uint8)
    for model_id, name in enumerate(label_names):
        lookup[model_id] = LABEL_TABLE.get(_normalize_name(name), SceneClass.OTHER)
    return lookup[np.asarray(model_labels)]


def mark_own_body(masks: list, band_fraction: float = 0.35, stable_fraction: float = 0.9) -> list:
    """Find the filming skier's skis, hands and poles across a shot.

    Only the bottom band of the image is searched, because that is where a
    POV camera sees its own skier. A pixel there counts as own body when it
    keeps the same non-snow, non-sky label in at least stable_fraction of
    frames. Those pixels are relabeled OWN_BODY in every mask, in place.
    """
    if not masks:
        return masks
    stack = np.stack([mask.labels for mask in masks])  # frames x height x width
    height = stack.shape[1]
    band_rows = int(height * band_fraction)
    band = stack[:, height - band_rows:]

    reference = band[len(band) // 2]
    agreement = (band == reference).mean(axis=0)
    candidate = (reference != SceneClass.SNOW) & (reference != SceneClass.SKY)
    own_body = candidate & (agreement >= stable_fraction)

    for mask in masks:
        mask.labels[height - band_rows:][own_body] = SceneClass.OWN_BODY
    return masks
