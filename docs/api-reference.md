# API Reference

## Base URL

```
http://localhost:8000/v1
```

## Authentication

All endpoints require Bearer token authentication:

```
Authorization: Bearer <your-token>
```

## Endpoints

### POST /v1/predict

Run inference on input data.

**Request:**
```json
{
  "inputs": [[1.0, 2.0, 3.0, 4.0]],
  "parameters": {
    "temperature": 0.7,
    "top_k": 50
  }
}
```

**Response:**
```json
{
  "outputs": [[0.1, 0.2, 0.3, 0.4]],
  "latency_ms": 12.5,
  "model": "resnet50",
  "batch_size": 1,
  "cached": false
}
```

### GET /v1/model/info

Get information about the loaded model.

**Response:**
```json
{
  "name": "resnet50",
  "format": "onnx",
  "input_shapes": [[1, 3, 224, 224]],
  "output_shapes": [[1, 1000]],
  "precision": "fp32",
  "device": "cuda:0"
}
```

### GET /v1/stats

Get engine statistics and metrics.

**Response:**
```json
{
  "model": "resnet50",
  "device": "cuda:0",
  "precision": "fp32",
  "optimization_level": 2,
  "total_requests": 1234,
  "metrics": {
    "latency": {
      "p50_ms": 10.5,
      "p90_ms": 15.2,
      "p95_ms": 18.7,
      "p99_ms": 25.1
    }
  }
}
```

### GET /health

Health check endpoint (no auth required).

**Response:**
```json
{
  "status": "healthy",
  "version": "0.1.0"
}
```

## Error Codes

| Code | Description |
|------|-------------|
| 400 | Bad Request - Invalid input |
| 401 | Unauthorized - Missing or invalid token |
| 429 | Too Many Requests - Rate limit exceeded |
| 500 | Internal Server Error |
| 503 | Service Unavailable - Engine not ready |
