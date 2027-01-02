"""Where each photo was taken. COLMAP finds it by looking for the same spots in several photos."""
import os

import cv2
import numpy as np
import pycolmap

SPOTS = 6000            # how many spots to look for in each photo


def picture(path):
    """OpenCV cannot open a file itself if a folder on the way has an accent in its name on Windows."""
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


class View:
    """One photo without the bend of its lens, and the camera that took it."""

    def __init__(self, folder, scene, image):
        pose = image.cam_from_world()
        camera = scene.cameras[image.camera_id]
        self.name = image.name
        self.turn, self.shift = pose.rotation.matrix(), np.array(pose.translation)
        self.place = -self.turn.T @ self.shift
        self.lens = camera.calibration_matrix() - [[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]]     # OpenCV counts from the middle of the first pixel
        self.picture = picture(os.path.join(folder, "images", image.name))
        self.height, self.width = self.picture.shape[:2]
        seen = [spot for spot in image.points2D if spot.has_point3D()]
        self.spots = np.array([spot.point3D_id for spot in seen], np.int64)
        self.points = np.array([scene.points3D[number].xyz for number in self.spots]).reshape(-1, 3)

    def look(self, points):
        """Where points are in the photo (pixels), and how far away they are."""
        here = points @ self.turn.T + self.shift
        far = here[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            flat = here[:, :2] / far[:, None]
        return flat * self.lens[[0, 1], [0, 1]] + self.lens[:2, 2], far

    def rays(self):
        """The direction of every pixel as the camera sees it, one unit deep."""
        across, down = np.meshgrid(np.arange(self.width), np.arange(self.height))
        flat = np.stack([across, down], -1).astype(np.float32)
        return (flat - self.lens[:2, 2].astype(np.float32)) / self.lens[[0, 1], [0, 1]].astype(np.float32)


def find(pictures, groups, work):
    """Returns the folder of the largest group of photos that fit together, or None."""
    pycolmap.set_random_seed(0)
    data, found = os.path.join(work, "spots.db"), os.path.join(work, "found")
    os.makedirs(found)
    spots = pycolmap.FeatureExtractionOptions()
    spots.sift.max_num_features = SPOTS
    for names, zoom in groups:
        reader = pycolmap.ImageReaderOptions()
        if zoom:
            high, wide = picture(os.path.join(pictures, names[0])).shape[:2]
            reader.camera_params = f"{zoom},{wide / 2},{high / 2},0"
        pycolmap.extract_features(data, pictures, names, pycolmap.CameraMode.SINGLE, reader, spots)
    pycolmap.match_exhaustive(data)
    steps = pycolmap.IncrementalPipelineOptions()
    steps.min_model_size = 3
    steps.multiple_models = True
    scenes = pycolmap.incremental_mapping(data, pictures, found, steps)
    if not scenes:
        return None
    return os.path.join(found, str(max(scenes, key=lambda number: scenes[number].num_reg_images())))


def straighten(pictures, found, out, size):
    """Photos without the bend of the lens, not larger than this. Returns the views in the order of their names."""
    options = pycolmap.UndistortCameraOptions()
    options.max_image_size = size
    pycolmap.undistort_images(out, found, pictures, undistort_options=options)
    scene = pycolmap.Reconstruction(os.path.join(out, "sparse"))
    views = [View(out, scene, image) for image in scene.images.values() if image.has_pose]
    return sorted(views, key=lambda view: view.name)


def upwards(views):
    """Which way is up. Most people hold the camera level, so the lower edges of all photos lie flat."""
    level = np.stack([view.turn[0] for view in views])
    roughly = -np.sum([view.turn[1] for view in views], 0)
    roughly /= np.linalg.norm(roughly)
    size, ways = np.linalg.eigh(level.T @ level / len(views))
    up = ways[:, 0] * np.sign(ways[:, 0] @ roughly)
    if size[1] < 0.05 or up @ roughly < 0.8:        # all taken from about the same side: that says too little
        up = roughly
    return up


def target(views):
    """The spot that all cameras look at."""
    left = [np.eye(3) - np.outer(view.turn[2], view.turn[2]) for view in views]
    return np.linalg.lstsq(np.sum(left, 0), np.sum([part @ view.place for part, view in zip(left, views)], 0), rcond=None)[0]


def gap(views, up, middle):
    """The largest part of the circle around the thing, in degrees, from which there is no photo."""
    side = np.cross(up, [1, 0, 0] if abs(up[0]) < 0.9 else [0, 1, 0])
    ways = np.stack([view.place - middle for view in views])
    turns = np.sort(np.arctan2(ways @ np.cross(up, side), ways @ side))
    return np.degrees(np.diff(turns, append=turns[0] + 2 * np.pi).max())
