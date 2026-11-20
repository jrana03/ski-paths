# Glossary

## Skiing
- **Fall line:** the direct downhill direction at a given point.
- **Moguls:** bumps formed on a slope as many skiers turn in the same places.
- **Slope angle:** how steep the ground is, in degrees from flat.
- **Roughness:** how bumpy the snow is: the spread of the surface around a smooth fitted plane.

## Sensors and data
- **POV (point of view):** footage filmed from the skier's perspective.
- **IMU (inertial measurement unit):** sensor measuring acceleration and rotation.
- **GPS (Global Positioning System):** satellite-based location and speed.
- **GPMF (General Purpose Metadata Format):** GoPro's format for sensor data inside video files.
- **Elevation map:** a grid of ground heights.
- **Telemetry:** sensor readings recorded alongside video.
- **CUDA (Compute Unified Device Architecture):** NVIDIA's system for running calculations on graphics cards.
- **GPU (graphics processing unit):** the hardware most neural networks run on.
- **YAML (YAML Ain't Markup Language):** a readable format for configuration files.

## Machine learning
- **AI (artificial intelligence):** software performing tasks that normally need human judgment.
- **ML (machine learning):** AI that learns patterns from data.
- **Pre-trained model:** a model already trained by someone else.
- **Fine-tuning / transfer learning:** further training a pre-trained model on your data.
- **Baseline:** a simple method used as the score to beat.
- **Overfitting:** memorizing training data rather than learning general patterns.
- **Data leakage:** test information accidentally reaching training, which inflates scores.
- **Transformer:** a neural network that weighs which parts of its input matter most.
- **Attention:** the transformer mechanism for that weighting.
- **Epoch:** one full pass over the training data.
- **Calibration:** whether stated uncertainty matches actual error rates.
- **NLL (negative log-likelihood):** a loss that rewards accurate predictions and honest uncertainty.

## Computer vision models
- **Segmentation:** assigning a category to every pixel.
- **Mask2Former:** a transformer-based segmentation network that predicts a set of masks, each with a class.
- **COCO panoptic:** a labeled image dataset with 133 classes, including snow; Mask2Former's weights here were trained on it.
- **SAM 2 (Segment Anything Model 2):** outlines objects from a click; useful for labeling.
- **Depth Anything V2:** estimates per-pixel distance from one image.
- **Monocular depth:** estimating depth from a single camera.
- **GeoCalib:** estimates gravity and camera properties from one image.
- **VGGT (Visual Geometry Grounded Transformer):** recovers camera positions and 3D structure from images.
- **YOLO (You Only Look Once):** a fast object detection family.
- **BoT-SORT:** a multi-object tracker with camera motion compensation; it builds on SORT (Simple Online and Realtime Tracking).
- **Re-identification:** recognizing the same person from appearance across frames.
- **Kalman filter:** combines motion predictions with noisy measurements.
- **Hungarian algorithm:** finds the best one-to-one matching between two sets.
- **PySceneDetect:** an open-source tool that finds editing cuts.

## Geometry
- **Intrinsics:** camera properties such as focal length that map 3D points to pixels.
- **Pinhole model:** the simple standard mathematical model of a camera.
- **Distortion:** curved-line effects caused by wide lenses.
- **Pose:** a camera's position and orientation.
- **Normal:** the unit direction pointing straight out of a surface.
- **RANSAC (Random Sample Consensus):** fits a model by repeatedly testing random samples, ignoring outliers.
- **Optical flow:** how image points move between frames.
- **PnP (Perspective-n-Point):** solves camera pose from matches between 3D points and pixels.
- **Drift:** small motion errors accumulating over time.
- **Hysteresis:** resisting a change of state until the reason for it is strong, which prevents flickering.

## Terrain and avoidance
- **Occupancy grid:** a map dividing space into free and blocked cells.
- **Distance transform:** computes each cell's distance to the nearest obstacle.
- **Connected components:** groups of touching cells, used to turn obstacle cells into whole trees or rocks.
- **Travel corridor:** the strip of snow the filming skier will cover in the next few seconds if they keep going.
- **Hazard:** anything in or near the corridor: a tree, rock, fence, or a skier predicted to be there when you arrive.
- **Time to contact:** seconds until the skier reaches a hazard at their current speed.
- **Detour:** the way around a hazard, drawn as an arrow on the snow.
- **Spline:** a smooth curve fitted through points.
- **HUD (heads-up display):** information overlaid on the view ahead.

## Metrics
- **IoU (intersection over union):** overlap between two regions, from 0 to 1.
- **Precision:** the share of detections that were correct.
- **Recall:** the share of real objects that were found.
- **mAP (mean average precision):** overall object detection score.
- **IDF1 (identification F1 score):** how consistently a tracker keeps correct identities.
- **Lead time:** how many seconds before reaching a hazard the warning appeared.
- **False alarm:** a warning shown when nothing was actually in the way.
- **ADE (average displacement error):** average distance from the true path.
- **FDE (final displacement error):** distance from the true end point.
