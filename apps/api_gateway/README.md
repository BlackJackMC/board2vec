# API Gateway message queue setup

Install the Gateway RabbitMQ dependency:

```powershell
python -m pip install -r apps/api_gateway/requirements-mq.txt
```

Start RabbitMQ with `docker compose up -d rabbitmq` from the repository root. The Gateway reads `RABBITMQ_URL`, which defaults to the local credentials in `.env.example`.

After the board upload finishes, call `POST /api/v1/boards/{board_id}/process`. The Gateway publishes `Board.Uploaded` to `board_events_exchange` and listens on `task_events_exchange` for `Task.Created` and `Task.Completed`, following `packages/contracts/inference_pipeline.yml`.

The Gateway uses a durable status queue named `api_gateway.task.status` by default. Set `API_GATEWAY_STATUS_QUEUE` to override it. The pipeline contract does not include a result URL or a failure event, so those values are not updated from RabbitMQ messages. Install the MQ dependency and start the Gateway before publishing pipeline events so the status queue is bound in time.
