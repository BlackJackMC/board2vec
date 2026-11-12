import contextlib
import json
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
import torch

if __package__:
    from .vendor.checkpoints import load_checkpoint_udf, load_checkpoint_ndc
    from .vendor.ndc_tools import init_base_coord, pre_to_map, map_to_lines
else:
    from vendor.checkpoints import load_checkpoint_udf, load_checkpoint_ndc
    from vendor.ndc_tools import init_base_coord, pre_to_map, map_to_lines


def prepare_region(image, corners, max_size):
    points = np.asarray(corners, dtype=np.float32)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    first = points.sum(axis=1).argmin()
    points = np.roll(points, -first, axis=0)

    top = np.linalg.norm(points[1] - points[0])
    bottom = np.linalg.norm(points[2] - points[3])
    left = np.linalg.norm(points[3] - points[0])
    right = np.linalg.norm(points[2] - points[1])
    width = round(max(top, bottom))
    height = round(max(left, right))
    if min(width, height) < 2 or max_size < 8:
        raise ValueError("Region is too small or max_size is less than 8")

    ratio = min(1, max_size / max(width, height))
    width = max(2, round(width * ratio))
    height = max(2, round(height * ratio))
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(points, target)
    inverse = cv2.getPerspectiveTransform(target, points)
    crop = cv2.warpPerspective(image, transform, (width, height), borderValue=(255, 255, 255))
    gray = Image.fromarray(crop).convert("L")
    gray = np.asarray(gray)

    padded_height = (height + 7) // 8 * 8
    padded_width = (width + 7) // 8 * 8
    padded = np.full((padded_height, padded_width), 255, dtype=np.uint8)
    padded[:height, :width] = gray
    tensor = torch.from_numpy(padded.astype(np.float32) / 255)
    tensor = tensor.unsqueeze(0)
    tensor = tensor.unsqueeze(0)
    return tensor, inverse, (width, height)


def predict_lines(tensor, udf_model, udf_args, ndc_model, ndc_args):
    with torch.inference_mode():
        udf, _ = udf_model.forward_with_downscale_outs(tensor)
        udf = udf * udf_args.dist_clip
        udf = udf.clamp(0, ndc_args.dist_clip)
        udf = udf / ndc_args.dist_clip

        grid_size = [1]
        if udf_args.up_scale:
            grid_size = [0.5]
        base = init_base_coord(udf[..., :-1, :-1], tensor.device, grid_size)
        edges, points = ndc_model(udf, grid_size)
        points = points + base
        points = points[0].permute(1, 2, 0).cpu().numpy()
        edges = edges.permute(0, 2, 3, 1)
        edges = edges[0, :, :, :-1]
        edge_x, edge_y, _ = pre_to_map(edges)
        edge_map = torch.stack((edge_x, edge_y), dim=-1)
        edge_map = edge_map.cpu().numpy()

    lines, _, _, _ = map_to_lines(edge_map, points, refine=True)
    return lines.reshape(-1, 2, 2)


def render_svg(lines, inverse, region_size, board_size):
    width, height = board_size
    root = ET.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg",
        "width": str(width),
        "height": str(height),
        "viewBox": f"0 0 {width} {height}",
    })
    region_width, region_height = region_size
    for line in lines:
        line = np.asarray(line, dtype=np.float32)
        if not np.isfinite(line).all():
            raise ValueError("Nonfinite DeepSketch coordinates")
        line[:, 0] = np.clip(line[:, 0], 0, region_width - 1)
        line[:, 1] = np.clip(line[:, 1], 0, region_height - 1)
        points = cv2.perspectiveTransform(line[None], inverse)[0]
        start, end = points
        if np.allclose(start, end):
            continue
        path = f"M {start[0]:.3f} {start[1]:.3f} L {end[0]:.3f} {end[1]:.3f}"
        ET.SubElement(root, "path", {
            "d": path,
            "fill": "none",
            "stroke": "black",
            "stroke-width": "1",
            "stroke-linecap": "round",
        })
    return ET.tostring(root, encoding="unicode")


def infer(request):
    if not request["boxes"]:
        return {"svgs": []}
    torch.set_num_threads(4)
    device = request["device"]
    udf_model, udf_args = load_checkpoint_udf(request["udf_weights"])
    ndc_model, ndc_args = load_checkpoint_ndc(request["ndc_weights"])
    udf_model = udf_model.to(device)
    ndc_model = ndc_model.to(device)
    ndc_model.device = device
    udf_model.eval()
    ndc_model.eval()

    with Image.open(request["image"]) as source:
        image = np.asarray(source.convert("RGB"))
    board_size = (image.shape[1], image.shape[0])
    svgs = []
    for corners in request["boxes"]:
        tensor, inverse, size = prepare_region(image, corners, request["max_size"])
        tensor = tensor.to(device)
        lines = predict_lines(tensor, udf_model, udf_args, ndc_model, ndc_args)
        svg = render_svg(lines, inverse, size, board_size)
        svgs.append(svg)
    return {"svgs": svgs}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        result = infer(request)
    print(json.dumps(result, allow_nan=False))
