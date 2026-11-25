import math
import re
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from app.dtos.rectification import DerectificationResultDTO, RectificationResultDTO
from app.interfaces.rectify_board import BoardRectifierGateway
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

_PATH_TOKEN_RE = re.compile(
    r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
)
_NUMBER_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def _project_point(homography: np.ndarray, x: float, y: float) -> tuple[float, float]:
    vec = homography @ np.array([x, y, 1.0], dtype=np.float64)
    w = vec[2]
    if abs(w) < 1e-12:
        raise ValueError("Perspective derectification produced a point at infinity.")
    return float(vec[0] / w), float(vec[1] / w)


def _format_num(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _transform_path_d(d: str, homography: np.ndarray) -> str:
    tokens = _PATH_TOKEN_RE.findall(d)
    if not tokens:
        return d

    out: list[str] = []
    idx = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0

    def next_float() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    def is_number(token: str) -> bool:
        return not token[0].isalpha()

    while idx < len(tokens):
        if tokens[idx][0].isalpha():
            cmd = tokens[idx]
            idx += 1
        elif not cmd:
            raise ValueError(f"SVG path data must start with a command: {d!r}")

        if cmd in ("Z", "z"):
            out.append("Z")
            cx, cy = sx, sy
            cmd = ""
            continue

        is_rel = cmd.islower()
        upper = cmd.upper()

        if upper in ("M", "L", "T"):
            while idx < len(tokens) and is_number(tokens[idx]):
                x, y = next_float(), next_float()
                if is_rel:
                    x += cx
                    y += cy
                px, py = _project_point(homography, x, y)
                emit_cmd = upper
                out.append(f"{emit_cmd} {_format_num(px)} {_format_num(py)}")
                cx, cy = x, y
                if upper == "M":
                    sx, sy = cx, cy
                    upper = "L"
                    cmd = "l" if is_rel else "L"
        elif upper == "H":
            while idx < len(tokens) and is_number(tokens[idx]):
                x = next_float() + (cx if is_rel else 0.0)
                px, py = _project_point(homography, x, cy)
                out.append(f"L {_format_num(px)} {_format_num(py)}")
                cx = x
        elif upper == "V":
            while idx < len(tokens) and is_number(tokens[idx]):
                y = next_float() + (cy if is_rel else 0.0)
                px, py = _project_point(homography, cx, y)
                out.append(f"L {_format_num(px)} {_format_num(py)}")
                cy = y
        elif upper == "C":
            while idx < len(tokens) and is_number(tokens[idx]):
                x1, y1 = next_float(), next_float()
                x2, y2 = next_float(), next_float()
                x, y = next_float(), next_float()
                if is_rel:
                    x1 += cx
                    y1 += cy
                    x2 += cx
                    y2 += cy
                    x += cx
                    y += cy
                p1 = _project_point(homography, x1, y1)
                p2 = _project_point(homography, x2, y2)
                p = _project_point(homography, x, y)
                out.append(
                    f"C {_format_num(p1[0])} {_format_num(p1[1])} "
                    f"{_format_num(p2[0])} {_format_num(p2[1])} "
                    f"{_format_num(p[0])} {_format_num(p[1])}"
                )
                cx, cy = x, y
        elif upper in ("S", "Q"):
            while idx < len(tokens) and is_number(tokens[idx]):
                x1, y1 = next_float(), next_float()
                x, y = next_float(), next_float()
                if is_rel:
                    x1 += cx
                    y1 += cy
                    x += cx
                    y += cy
                p1 = _project_point(homography, x1, y1)
                p = _project_point(homography, x, y)
                out.append(
                    f"{upper} {_format_num(p1[0])} {_format_num(p1[1])} "
                    f"{_format_num(p[0])} {_format_num(p[1])}"
                )
                cx, cy = x, y
        elif upper == "A":
            while idx < len(tokens) and is_number(tokens[idx]):
                _rx, _ry = next_float(), next_float()
                _rot = next_float()
                _large_arc, _sweep = next_float(), next_float()
                x, y = next_float(), next_float()
                if is_rel:
                    x += cx
                    y += cy
                px, py = _project_point(homography, x, y)
                out.append(f"L {_format_num(px)} {_format_num(py)}")
                cx, cy = x, y
        else:
            raise ValueError(f"Unsupported SVG path command: {cmd!r}")

    return " ".join(out)


def _transform_points_attr(points_str: str, homography: np.ndarray) -> str:
    nums = [float(val) for val in _NUMBER_RE.findall(points_str)]
    transformed: list[str] = []
    for i in range(0, len(nums) - 1, 2):
        px, py = _project_point(homography, nums[i], nums[i + 1])
        transformed.append(f"{_format_num(px)},{_format_num(py)}")
    return " ".join(transformed)


class OpenCVRectifier(BoardRectifierGateway):
    def rectify(
        self,
        board: Board,
        bounding_box: BoundingBox,
    ) -> RectificationResultDTO:
        (tl, tr, br, bl) = bounding_box.corners

        max_width = max(
            int(math.hypot(br[0] - bl[0], br[1] - bl[1])),
            int(math.hypot(tr[0] - tl[0], tr[1] - tl[1])),
        )

        max_height = max(
            int(math.hypot(tr[0] - br[0], tr[1] - br[1])),
            int(math.hypot(tl[0] - bl[0], tl[1] - bl[1])),
        )

        new_bounding_box = BoundingBox(
            [(0, 0), (max_width - 1, 0), (max_width - 1, max_height - 1), (0, max_height - 1)]
        )

        board_img = cv2.imdecode(
            np.asarray(bytearray(board.data), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if board_img is None:
            raise ValueError("Failed to decode board image bytes.")
        original_height, original_width = board_img.shape[:2]

        transform = cv2.getPerspectiveTransform(
            np.float32(bounding_box.corners),
            np.float32(new_bounding_box.corners),
        )
        rectified_board_img = cv2.warpPerspective(board_img, transform, (max_width, max_height))

        ext = board.extension if board.extension.startswith(".") else f".{board.extension}"
        success, encoded_img = cv2.imencode(ext, rectified_board_img)
        if not success:
            raise ValueError(
                f"Failed to encode rectified board with extension '{board.extension}'."
            )

        rectified_board = Board(
            id=board.id,
            data=encoded_img.tobytes(),
            extension=board.extension,
        )

        return RectificationResultDTO(
            board=rectified_board,
            width=max_width,
            height=max_height,
            original_width=original_width,
            original_height=original_height,
            source_polygon=bounding_box,
        )

    def derectify(
        self,
        svg: str,
        rectification: RectificationResultDTO,
    ) -> DerectificationResultDTO:
        if rectification.source_polygon is None:
            raise ValueError("RectificationResultDTO.source_polygon is required for derectification")
        if rectification.original_width <= 0 or rectification.original_height <= 0:
            raise ValueError("RectificationResultDTO must contain valid original image dimensions")

        flat_corners = np.float32(
            [
                (0, 0),
                (rectification.width - 1, 0),
                (rectification.width - 1, rectification.height - 1),
                (0, rectification.height - 1),
            ]
        )
        original_corners = np.float32(rectification.source_polygon.corners)
        inverse_homography = cv2.getPerspectiveTransform(flat_corners, original_corners).astype(
            np.float64
        )

        root = ET.fromstring(svg)
        orig_w = rectification.original_width
        orig_h = rectification.original_height

        for elem in root.iter():
            local_tag = elem.tag.split("}")[-1]
            if local_tag == "svg":
                elem.attrib["width"] = str(orig_w)
                elem.attrib["height"] = str(orig_h)
                elem.attrib["viewBox"] = f"0 0 {orig_w} {orig_h}"
            elif local_tag == "path" and "d" in elem.attrib:
                elem.attrib["d"] = _transform_path_d(elem.attrib["d"], inverse_homography)
            elif local_tag in ("polyline", "polygon") and "points" in elem.attrib:
                elem.attrib["points"] = _transform_points_attr(
                    elem.attrib["points"], inverse_homography
                )
            elif local_tag == "line":
                if all(attr in elem.attrib for attr in ("x1", "y1", "x2", "y2")):
                    p1 = _project_point(
                        inverse_homography,
                        float(elem.attrib["x1"]),
                        float(elem.attrib["y1"]),
                    )
                    p2 = _project_point(
                        inverse_homography,
                        float(elem.attrib["x2"]),
                        float(elem.attrib["y2"]),
                    )
                    elem.attrib["x1"] = _format_num(p1[0])
                    elem.attrib["y1"] = _format_num(p1[1])
                    elem.attrib["x2"] = _format_num(p2[0])
                    elem.attrib["y2"] = _format_num(p2[1])

        derectified_svg = ET.tostring(root, encoding="unicode")
        return DerectificationResultDTO(
            svg=derectified_svg,
            width=orig_w,
            height=orig_h,
        )
