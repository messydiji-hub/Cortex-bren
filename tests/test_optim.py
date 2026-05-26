"""Tests for optimization module."""

import pytest
import numpy as np

from cortex.optim.quantizer import Quantizer, QuantizationConfig, QuantizationType
from cortex.optim.cache import InferenceCache
from cortex.optim.batcher import DynamicBatcher
from cortex.optim.pruner import Pruner, PruningConfig, PruningMethod


class TestQuantizer:
    """Tests for Quantizer."""

    def test_fp16_quantization(self):
        quantizer = Quantizer(QuantizationConfig(quant_type=QuantizationType.FP16))

        data = np.random.randn(10, 10).astype(np.float32)
        quantized = quantizer.quantize_fp16(data)

        assert quantized.dtype == np.float16
        assert quantized.shape == data.shape

    def test_int8_quantization(self):
        quantizer = Quantizer(QuantizationConfig(quant_type=QuantizationType.INT8))

        data = np.random.randn(10, 10).astype(np.float32)
        quantized = quantizer.quantize_int8(data)

        assert quantized.dtype == np.int8
        assert np.all(quantized >= -128)
        assert np.all(quantized <= 127)

    def test_dequantize_roundtrip(self):
        quantizer = Quantizer(QuantizationConfig(quant_type=QuantizationType.INT8))

        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        quantizer.compute_quantization_params(data)
        quantized = quantizer.quantize_int8(data)
        dequantized = quantizer.dequantize_int8(quantized)

        # Should be approximately equal (some quantization error)
        np.testing.assert_allclose(data, dequantized, atol=0.2)

    def test_speedup_estimate(self):
        quantizer = Quantizer(QuantizationConfig(quant_type=QuantizationType.FP16))
        assert quantizer.estimate_speedup() > 1.0


class TestInferenceCache:
    """Tests for InferenceCache."""

    def test_cache_hit(self, cache):
        inputs = [np.array([1.0, 2.0, 3.0])]
        result = {"prediction": [0.5, 0.3, 0.2]}

        cache.put(inputs, result)
        cached = cache.get(inputs)

        assert cached is not None
        assert cached == result

    def test_cache_miss(self, cache):
        inputs = [np.array([1.0, 2.0, 3.0])]
        assert cache.get(inputs) is None

    def test_cache_eviction(self):
        cache = InferenceCache(max_size=2)

        cache.put([np.array([1.0])], "result1")
        cache.put([np.array([2.0])], "result2")
        cache.put([np.array([3.0])], "result3")

        # First entry should be evicted
        assert cache.get([np.array([1.0])]) is None
        assert cache.get([np.array([3.0])]) == "result3"

    def test_cache_stats(self, cache):
        stats = cache.get_stats()
        assert "size" in stats
        assert "hit_rate" in stats


class TestDynamicBatcher:
    """Tests for DynamicBatcher."""

    def test_submit_request(self, batcher):
        inputs = [np.array([1.0, 2.0])]
        request = batcher.submit(inputs)

        assert request.id.startswith("req_")
        assert request.inputs == inputs

    def test_collect_batch(self, batcher):
        for i in range(5):
            batcher.submit([np.array([float(i)])])

        batch = batcher.collect_batch()
        assert len(batch) <= batcher._max_batch_size

    def test_batcher_stats(self, batcher):
        stats = batcher.get_stats()
        assert "queue_size" in stats
        assert "total_batches" in stats


class TestPruner:
    """Tests for Pruner."""

    def test_magnitude_pruning(self):
        pruner = Pruner(PruningConfig(sparsity=0.5, method=PruningMethod.MAGNITUDE))

        weights = np.random.randn(10, 10).astype(np.float32)
        pruned, mask = pruner.prune(weights, "test_layer")

        # Approximately 50% should be zero
        sparsity = 1.0 - np.mean(mask)
        assert 0.3 < sparsity < 0.7  # Allow some variance

    def test_structured_pruning(self):
        pruner = Pruner(PruningConfig(sparsity=0.5, method=PruningMethod.STRUCTURED))

        weights = np.random.randn(10, 10).astype(np.float32)
        pruned, mask = pruner.prune(weights, "test_layer")

        # Entire rows should be zeroed
        for i in range(10):
            row = mask[i]
            assert np.all(row == row[0])  # All same value in row

    def test_speedup_estimate(self):
        pruner = Pruner(PruningConfig(sparsity=0.5))
        weights = np.random.randn(10, 10).astype(np.float32)
        pruner.prune(weights, "layer1")

        speedup = pruner.estimate_speedup()
        assert speedup > 1.0
