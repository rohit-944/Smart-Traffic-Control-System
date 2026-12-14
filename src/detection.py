"""Deep learning: count vehicles per side with YOLO (ultralytics)."""

# COCO class ids: car, motorcycle, bus, truck
VEHICLE_CLASSES = [2, 3, 5, 7]
_model = None


def _get_model(weights="yolov8n.pt"):
    global _model
    if _model is None:
        from ultralytics import YOLO  # imported lazily; weights download on first use

        _model = YOLO(weights)
    return _model


def count_vehicles(image, conf=0.3):
    """Return the number of vehicles in an image (path or numpy array)."""
    result = _get_model().predict(image, classes=VEHICLE_CLASSES, conf=conf, verbose=False)[0]
    return len(result.boxes)


def count_all_sides(images):
    """images: dict side -> image. Returns dict side -> vehicle count (the queues)."""
    return {side: count_vehicles(img) for side, img in images.items()}
