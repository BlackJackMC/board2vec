import contextlib
import json
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from vendor.craft import CRAFT
from vendor.refinenet import RefineNet
from vendor import craft_utils, imgproc


def load_model(model, weights, device):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]

    parameters = {}
    for name, value in state.items():
        name = name.removeprefix("module.")
        parameters[name] = value

    model.load_state_dict(parameters, strict=True)
    model = model.to(device)
    model.eval()
    return model


def detect(image, model, options, refiner=None):
    resized, ratio, _ = imgproc.resize_aspect_ratio(
        image,
        options["canvas_size"],
        cv2.INTER_LINEAR,
        mag_ratio=options["mag_ratio"],
    )
    normalized = imgproc.normalizeMeanVariance(resized)
    tensor = torch.from_numpy(normalized)
    tensor = tensor.permute(2, 0, 1)
    tensor = tensor.unsqueeze(0)
    tensor = tensor.to(options["device"])

    with torch.inference_mode():
        scores, features = model(tensor)
        text_scores = scores[0, :, :, 0]
        link_scores = scores[0, :, :, 1]
        if refiner is not None:
            refined_scores = refiner(scores, features)
            link_scores = refined_scores[0, :, :, 0]

        text_map = text_scores.cpu().numpy()
        link_map = link_scores.cpu().numpy()

    boxes, _ = craft_utils.getDetBoxes(
        text_map,
        link_map,
        options["text_threshold"],
        options["link_threshold"],
        options["low_text"],
    )
    scale = 1 / ratio
    boxes = craft_utils.adjustResultCoordinates(boxes, scale, scale)
    return boxes


def infer(options):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    device = options["device"]

    with Image.open(options["image"]) as source:
        image = source.convert("RGB")
        image = np.asarray(image)

    model = CRAFT(pretrained=False)
    model = load_model(model, options["weights"], device)

    refiner = None
    if options["refiner_weights"]:
        refiner = RefineNet()
        refiner = load_model(refiner, options["refiner_weights"], device)

    boxes = detect(image, model, options, refiner)
    coordinates = []
    for box in boxes:
        coordinates.append(box.tolist())
    return {"boxes": coordinates}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        result = infer(request)
    response = json.dumps(result, allow_nan=False)
    print(response)
