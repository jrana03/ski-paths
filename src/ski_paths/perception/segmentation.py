"""Label each pixel as snow, obstacle, person and so on. Learning step 1.4.

The rest of the project only sees SceneClass, so models can be swapped here.
"""

from __future__ import annotations


class SceneSegmenter:
    def __init__(self, config: dict):
        """Pseudocode: load SegFormer weights and move the model to the GPU."""
        raise NotImplementedError("Step 1.4")

    def predict(self, frame):
        """Return a SceneMask for a Frame.

        Pseudocode:
            prepare the image as the model expects
            run the model without tracking gradients
            resize the output back to the frame's size
            take the highest-scoring class per pixel
            convert model labels to SceneClass with map_model_labels
            return SceneMask
        """
        raise NotImplementedError("Step 1.4")


def map_model_labels(model_labels, label_names: list[str]):
    """Translate the model's many classes into SceneClass values.

    Pseudocode:
        build a table such as "snow" -> SNOW, "tree" -> TREE, "person" -> PERSON
        apply the table to all pixels
        send anything unrecognized to OTHER
    """
    raise NotImplementedError("Step 1.4")


def mark_own_body(masks: list):
    """Find the filming skier's skis, hands and poles across a shot.

    Pseudocode:
        look at the bottom part of the image
        find regions that stay in nearly the same place throughout the shot
        relabel those regions OWN_BODY in every mask
    """
    raise NotImplementedError("Step 1.4")
