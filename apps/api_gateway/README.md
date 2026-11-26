# API Gateway message queue setup

Install the Gateway RabbitMQ dependency:

```powershell
python -m pip install -r apps/api_gateway/requirements-mq.txt
```

Start RabbitMQ with `docker compose up -d rabbitmq` from the repository root. The Gateway reads `RABBITMQ_URL`, which defaults to the local credentials in `.env.example`.

After the board upload finishes, call `POST /api/v1/boards/{board_id}/process`. The Gateway publishes the `Board.Uploaded` event using the exchange, routing key, headers, and payload defined in `packages/contracts/inference_pipeline.yml`.
