# API Gateway gRPC setup

Install the Gateway gRPC dependencies:

```powershell
python -m pip install -r apps/api_gateway/requirements-grpc.txt
```

From the repository root, generate the Python client for the proposed pipeline contract:

```powershell
python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. packages/contracts/inference_pipeline.proto
```

Set the pipeline address before starting the Gateway:

```powershell
$env:INFERENCE_PIPELINE_GRPC_TARGET = "localhost:50051"
python -m uvicorn --app-dir apps/api_gateway/src presentation.main:app --reload
```

The pipeline contract is a draft. The processing endpoint returns `503` until its gRPC server and generated client are available.
