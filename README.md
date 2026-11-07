# meeting-intelligence-assistant

This repository is the backend of the project

## System architecture

The backend follows the proposed [Clean Architecture decision](docs/adr/010-choose-backend-clean-architecture.md):

| Area                  | Responsibility                          |
| --------------------- | --------------------------------------- |
| `src/api/`            | FastAPI endpoints and HTTP responses    |
| `src/application/`    | Coordinate processing workflows         |
| `src/domain/`         | Framework-independent data and rules    |
| `src/infrastructure/` | Video, model, SVG, and storage adapters |

Dependencies point inward: `api` and `infrastructure` use `application` and `domain`; `domain` does not depend on them. The planned MVP flow is **upload video → select a frame → generate SVG → preview/download**.

## DeepSketch

`src/infra/deepsketch/svg.py` implement `SvgModelGateway`; `runtime.py` chạy bằng
Python riêng; `requirements.txt` dành cho env đó. `vendor` giữ mạng UDF/NDC,
checkpoint loaders và phần dựng nét từ upstream, kèm LICENSE và link commit trong source.
Không cần Inkscape, server hoặc UI upstream. Mỗi vùng đầu vào trả một SVG theo tọa độ
của cả Board. Model chỉ load một lần trong mỗi request có nhiều vùng.

```python
from infra.deepsketch.svg import DeepSketchModel

model = DeepSketchModel(
    python="C:/Users/ad/miniconda3/envs/deepsketch/python.exe",
    udf_weights="data/models/deepsketch/udf_light.pth",
    ndc_weights="data/models/deepsketch/ndc_light.pth",
    device="cpu",
)
svgs = model.predict(board, boxes)
```

Weights official: https://huggingface.co/waterheater/deepsketch
Source: https://github.com/Nauhcnay/Deep-Sketch-Vectorization

Cài requirements vào env model, không cài vào backend. Torch CPU/CUDA phải phù hợp
thiết bị đã chọn. Test mặc định chỉ chạy các kiểm tra nhẹ; bật inference thật bằng:

```powershell
$env:DEEPSKETCH_PYTHON="C:/Users/ad/miniconda3/envs/deepsketch/python.exe"
.venv-craft/Scripts/python.exe -m pytest tests/unit/infra/test_deepsketch.py -v -s
```

Test thật dùng hình hộp, đường nối và ellipse, lưu input PNG và SVG trong
`tests/artifacts/deepsketch_sketch_shapes*`. Đây là smoke test, không phải benchmark
chất lượng trên bảng trắng. Crop xoay được đưa về ảnh thẳng bằng perspective transform,
resize giới hạn max_size, pad trắng đến bội số 8. Các nét được chuyển ngược về tọa độ
Board. Output là đoạn thẳng với bước làm sạch edge map của upstream; chưa mang theo
UI sửa topology, Anime2Sketch, line thinning, RDP hoặc fit đường Bézier.

## Mock và test SVG InkSight

`tests/shared/mocks/svg_input.py` đọc ảnh keyframe và danh sách vùng ở
`tests/shared/data/svg/<video_id>/<frame_id>.json`; mỗi box có x, y, w, h.
Dữ liệu local hiện dùng 8 vùng handwriting của vid_0001/06480 từ manifest đã chuẩn bị.
Ảnh/JSON local được gitignore; cần chuẩn bị chúng khi clone repo trên máy khác.

Test `test_inksight.py` giữ các kiểm tra unit và thêm test chạy weights thật.
Đặt `INKSIGHT_MODEL_PATH` đến thư mục SavedModel đầy đủ (có variables) rồi chạy pytest
bằng Python có TensorFlow/Text và pytest. Khi biến này không được đặt, chỉ nhánh model
thật được skip. Kết quả gồm SVG từng vùng và combined.svg trong
`tests/artifacts/inksight_vid_0001_06480/`. Trên máy này runtime TensorFlow nằm trong
container inksight-gpu, không phải env Windows inksight chưa cài TensorFlow.
