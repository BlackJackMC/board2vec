import math

import cv2
import numpy as np

from app.interfaces.rectify_board import BoardRectifierGateway
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

class OpenCVRectifier(BoardRectifierGateway):
    def rectify(self, board: Board, bounding_box: BoundingBox) -> tuple[Board, tuple[int, int]]:
        (tl, tr, br, bl) = bounding_box.corners
        
        max_width = max(
            int(math.hypot(br[0] - bl[0], br[1] - bl[1])),
            int(math.hypot(tr[0] - tl[0], tr[1] - tl[1])),
        )
        
        max_height = max(
            int(math.hypot(tr[0] - br[0], tr[1] - br[1])),
            int(math.hypot(tl[0] - bl[0], tl[1] - bl[1])),
        )
        
        new_bounding_box = BoundingBox([(0, 0), (max_width - 1, 0), (max_width - 1, max_height - 1), (0, max_height - 1)])
        
        board_img = cv2.imdecode(np.asarray(bytearray(board.data), dtype=np.uint8), cv2.IMREAD_COLOR)
        transform = cv2.getPerspectiveTransform(
            np.float32(bounding_box.corners), 
            np.float32(new_bounding_box.corners)
        )
        rectified_board_img = cv2.warpPerspective(board_img, transform, (max_width, max_height))

        ext = board.extension if board.extension.startswith(".") else f".{board.extension}"
        success, encoded_img = cv2.imencode(ext, rectified_board_img)
        if not success:
            raise ValueError(f"Failed to encode rectified board with extension '{board.extension}'.")

        rectified_board = Board(
            id=board.id,
            data=encoded_img.tobytes(),
            extension=board.extension,
        )

        return rectified_board, (max_width, max_height)