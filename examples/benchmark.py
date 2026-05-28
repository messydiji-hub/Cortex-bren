#!/usr/bin/env python3
"""Benchmarking script for Cortex-bren.

Measures performance of various optimization components.
"""

import time
import numpy as np


def benchmark_quantization():
    """Benchmark quantization performance."""
    from cortex.optim import Quantizer, QuantizationConfig
    from cortex.optim.quantizer import QuantizationType

    print("\nQuantization Benchmark")
    print("-" * 40)

    sizes = [(100, 100), (500, 500), (1000, 1000)]

    for size in sizes:
        data = np.random.randn(*size).astype(np.float32)

        # FP16
        q_fp16 = Quantizer(QuantizationConfig(quant_type=QuantizationType.FP16))
        start = time.perf_counter()
        for _ in range(100):
            q_fp16.quantize_fp16(data)
        fp16_time = (time.perf_counter() - start) / 100 * 1000

        # INT8
        q_int8 = Quantizer(QuantizationConfig(quant_type=QuantizationType.INT8))
        start = time.perf_counter()
        for _ in range(100):
            q_int8.quantize_int8(data)
        int8_time = (time.perf_counter() - start) / 100 * 1000

        print(f"  Size {size}: FP16={fp16_time:.2f}ms, INT8={int8_time:.2f}ms")


def benchmark_cache():
    """Benchmark cache performance."""
    from cortex.optim import InferenceCache

    print("\nCache Benchmark")
    print("-" * 40)

    cache = InferenceCache(max_size=10000)
    inputs = [np.random.randn(1, 3, 224, 224).astype(np.float32)]

    # Write performance
    start = time.perf_counter()
    for i in range(1000):
        cache.put(inputs, {"result": i})
    write_time = (time.perf_counter() - start) * 1000

    # Read performance (cache hits)
    start = time.perf_counter()
    for _ in range(1000):
        cache.get(inputs)
    read_time = (time.perf_counter() - start) * 1000

    print(f"  Write: {write_time:.2f}ms for 1000 entries ({write_time/1000:.3f}ms each)")
    print(f"  Read:  {read_time:.2f}ms for 1000 lookups ({read_time/1000:.3f}ms each)")
    print(f"  Hit rate: {cache.get_stats()['hit_rate']:.3f}")


def benchmark_batching():
    """Benchmark batching performance."""
    from cortex.optim import DynamicBatcher

    print("\nBatching Benchmark")
    print("-" * 40)

    batcher = DynamicBatcher(max_batch_size=32, max_latency_ms=50.0)

    # Submit many requests
    start = time.perf_counter()
    for i in range(100):
        batcher.submit([np.array([float(i)])])
    submit_time = (time.perf_counter() - start) * 1000

    # Collect batches
    start = time.perf_counter()
    batches = 0
    total_items = 0
    while True:
        batch = batcher.collect_batch()
        if not batch:
            break
        batches += 1
        total_items += len(batch)
    collect_time = (time.perf_counter() - start) * 1000

    print(f"  Submit: {submit_time:.2f}ms for 100 requests")
    print(f"  Collect: {collect_time:.2f}ms for {batches} batches ({total_items} items)")
    print(f"  Avg batch size: {total_items/max(batches, 1):.1f}")


def benchmark_profiling():
    """Benchmark profiling overhead."""
    from cortex.monitoring import Profiler

    print("\nProfiling Overhead Benchmark")
    print("-" * 40)

    profiler = Profiler()

    # Measure overhead
    start = time.perf_counter()
    for i in range(10000):
        with profiler.profile("test_operation"):
            _ = i * i
    profiled_time = (time.perf_counter() - start) * 1000

    # Measure without profiling
    start = time.perf_counter()
    for i in range(10000):
        _ = i * i
    bare_time = (time.perf_counter() - start) * 1000

    overhead = profiled_time - bare_time
    print(f"  With profiling: {profiled_time:.2f}ms")
    print(f"  Without profiling: {bare_time:.2f}ms")
    print(f"  Overhead: {overhead:.2f}ms ({overhead/10000*1000:.3f}us per call)")


def main():
    print("=" * 60)
    print("Cortex-bren Benchmark Suite")
    print("=" * 60)

    benchmark_quantization()
    benchmark_cache()
    benchmark_batching()
    benchmark_profiling()

    print("\n" + "=" * 60)
    print("Benchmarks complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
