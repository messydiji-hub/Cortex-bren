#!/usr/bin/env python3
"""Quickstart example for Cortex-bren.

Demonstrates basic usage of the Cortex inference engine.
"""

import numpy as np


def main():
    """Run a simple inference example."""
    print("=" * 60)
    print("Cortex-bren Quickstart")
    print("=" * 60)

    # For this example, we'll demonstrate the optimization modules
    # without requiring an actual model file

    from cortex.optim import Quantizer, QuantizationConfig, InferenceCache, DynamicBatcher
    from cortex.optim.quantizer import QuantizationType

    # 1. Quantization
    print("
1. Quantization Demo")
    print("-" * 40)

    quantizer = Quantizer(QuantizationConfig(quant_type=QuantizationType.FP16))
    data = np.random.randn(100, 100).astype(np.float32)

    quantized = quantizer.quantize_fp16(data)
    print(f"Original shape: {data.shape}, dtype: {data.dtype}")
    print(f"Quantized shape: {quantized.shape}, dtype: {quantized.dtype}")
    print(f"Estimated speedup: {quantizer.estimate_speedup()}x")
    print(f"Memory reduction: {quantizer.estimate_memory_reduction()}x")

    # 2. Caching
    print("
2. Caching Demo")
    print("-" * 40)

    cache = InferenceCache(max_size=100, ttl_seconds=60.0)

    inputs = [np.array([1.0, 2.0, 3.0])]
    result = {"prediction": [0.5, 0.3, 0.2]}

    # First call - cache miss
    cached = cache.get(inputs)
    print(f"Cache miss: {cached is None}")

    # Store result
    cache.put(inputs, result)

    # Second call - cache hit
    cached = cache.get(inputs)
    print(f"Cache hit: {cached is not None}")
    print(f"Cache stats: {cache.get_stats()}")

    # 3. Dynamic Batching
    print("
3. Dynamic Batching Demo")
    print("-" * 40)

    batcher = DynamicBatcher(max_batch_size=8, max_latency_ms=50.0)

    # Submit multiple requests
    for i in range(10):
        batcher.submit([np.array([float(i)])])

    # Collect a batch
    batch = batcher.collect_batch()
    print(f"Submitted 10 requests")
    print(f"Collected batch of size: {len(batch)}")
    print(f"Batcher stats: {batcher.get_stats()}")

    # 4. Profiling
    print("
4. Profiling Demo")
    print("-" * 40)

    from cortex.monitoring import Profiler

    profiler = Profiler()

    # Profile some operations
    for i in range(100):
        with profiler.profile("matrix_multiply"):
            np.random.randn(100, 100) @ np.random.randn(100, 100)

    for i in range(100):
        with profiler.profile("element_wise"):
            np.random.randn(100, 100) * np.random.randn(100, 100)

    print(profiler.report())

    # 5. Monitoring
    print("
5. Monitoring Demo")
    print("-" * 40)

    from cortex.monitoring import Dashboard, AlertManager, Alert, AlertSeverity
    from cortex.monitoring.alerts import AlertRule

    dashboard = Dashboard()
    alert_manager = AlertManager()

    # Add alert rule
    alert_manager.add_rule(AlertRule(
        name="high_latency",
        metric="latency_ms",
        condition="gt",
        threshold=100.0,
        severity=AlertSeverity.WARNING,
        message_template="Latency {value}ms exceeds threshold {threshold}ms",
    ))

    # Record some metrics
    for i in range(10):
        latency = np.random.uniform(5, 150)
        dashboard.record("latency_ms", latency)
        alert_manager.evaluate("latency_ms", latency)

    print(f"Dashboard summary: {dashboard.get_summary()}")
    print(f"Active alerts: {len(alert_manager.get_active_alerts())}")

    print("
" + "=" * 60)
    print("Quickstart complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
