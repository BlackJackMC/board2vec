# meeting-intelligence-assistant

This repository is the backend of the project

## System architecture

The backend follows the proposed [Clean Architecture decision](docs/adr/010-choose-backend-clean-architecture.md):

| Area | Responsibility |
| --- | --- |
| `src/api/` | FastAPI endpoints and HTTP responses |
| `src/application/` | Coordinate processing workflows |
| `src/domain/` | Framework-independent data and rules |
| `src/infrastructure/` | Video, model, SVG, and storage adapters |

Dependencies point inward: `api` and `infrastructure` use `application` and `domain`; `domain` does not depend on them. The planned MVP flow is **upload video → select a frame → generate SVG → preview/download**.

## CRAFT detection

Backend gọi CRAFT qua worker Python riêng, trả `Sequence[BoundingBox]`.
Hiện chỉ phát hiện vùng chữ, không nhận dạng thành chuỗi văn bản.

```python
from pathlib import Path
from domain.entities import Board
from infra.craft import CraftDetector

model = CraftDetector(
    python=".venv-craft/Scripts/python.exe",
    weights="data/models/craft/craft_mlt_25k.pth",
)
board = Board("board-001", Path("board.png").read_bytes())
boxes = model.predict(board)
```

Chạy từ thư mục gốc repo. Chuẩn bị worker độc lập với backend:

```powershell
uv venv --python 3.10 .venv-craft
uv pip install --python .venv-craft/Scripts/python.exe torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-craft/Scripts/python.exe -r src/infra/craft/requirements.txt
```

Đặt checkpoint CRAFT tại đường dẫn đã truyền. Source CRAFT lấy từ [NAVER CRAFT-pytorch](https://github.com/clovaai/CRAFT-pytorch),
giữ [LICENSE](src/infra/craft/vendor/LICENSE).

`detector.py` gọi worker và tạo BoundingBox; `worker.py` đọc/ghi JSON;
`runtime.py` load model và chạy detection. `vendor/` chứa mạng CRAFT và xử lý ảnh
của upstream. Mỗi lần predict nạp model trong một process mới rồi thoát.
Box giữ tọa độ ảnh gốc; lỗi worker được báo ra, không chuyển thành kết quả rỗng.

### Chạy thử CRAFT trên ảnh thật

Test dùng ảnh `tests/shared/data/keyframes/vid_0001/06480.png`.
Mock `tests/shared/mocks/detection_input.py` đọc ảnh thành Board, không cần file box JSON.
Có thể thay ảnh hoặc đổi video_id/frame_id trong fixture mock_input của test.
Máy hiện tại dùng ảnh đã sao chép từ dataset local PSEnet; ảnh test không được commit.

```powershell
uv pip install --python .venv-craft/Scripts/python.exe pytest==8.3.5
.venv-craft/Scripts/python.exe -m pytest tests/unit/infra/test_craft.py -v -s
```

Kết quả trực quan: `tests/artifacts/craft_vid_0001_06480.png`.
Test này chạy model và checkpoint thật trên CPU, tương tự test SigLIP2;
không còn mock subprocess. Nó kiểm tra model chạy và trả box hợp lệ trên frame có chữ,
không đo độ chính xác detection so với ground truth. Ảnh trắng hợp lệ có thể trả 0 box,
nhưng không phù hợp với assertion của test mẫu này.
