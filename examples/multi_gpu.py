#!/usr/bin/env python3
"""Multi-GPU inference example.

Demonstrates distributed inference across multiple GPU devices.
"""

from cortex.distributed import GPUManager, LoadBalancer, Orchestrator
from cortex.distributed.load_balancer import WorkerNode, LeastLoadedStrategy


def main():
    print("=" * 60)
    print("Multi-GPU Inference Example")
    print("=" * 60)

    # 1. GPU Discovery
    print("
1. Discovering GPUs...")
    gpu_manager = GPUManager()

    devices = gpu_manager.get_devices()
    if devices:
        for dev in devices:
            print(f"  GPU {dev.id}: {dev.name} ({dev.memory_free_mb:.0f}MB free)")
    else:
        print("  No GPUs found (running in CPU mode)")

    # 2. Setup Load Balancer
    print("
2. Setting up Load Balancer...")
    lb = LoadBalancer(strategy="least_loaded")

    # Add worker nodes
    workers = [
        WorkerNode(id="worker-1", host="10.0.0.1", port=8001, device="cuda:0", max_load=100),
        WorkerNode(id="worker-2", host="10.0.0.2", port=8002, device="cuda:1", max_load=100),
        WorkerNode(id="worker-3", host="10.0.0.3", port=8003, device="cuda:2", max_load=100),
    ]

    for worker in workers:
        lb.add_worker(worker)
        print(f"  Added {worker.id} at {worker.host}:{worker.port}")

    # 3. Setup Orchestrator
    print("
3. Setting up Orchestrator...")
    orchestrator = Orchestrator(load_balancer=lb, gpu_manager=gpu_manager)

    # Submit tasks
    print("
4. Submitting tasks...")
    task_ids = []
    for i in range(10):
        task_id = orchestrator.submit_task(
            model="resnet50",
            inputs={"image": f"input_{i}.npy"},
            require_gpu=True,
        )
        task_ids.append(task_id)
        print(f"  Submitted task {task_id}")

    # Simulate task completion
    print("
5. Completing tasks...")
    for task_id in task_ids[:5]:
        orchestrator.complete_task(task_id, result={"class": "cat", "confidence": 0.95})
        print(f"  Completed task {task_id}")

    # Get stats
    print("
6. Orchestrator Stats:")
    stats = orchestrator.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    # Worker selection demo
    print("
7. Load Balancer Demo:")
    for i in range(5):
        worker = lb.select_worker()
        if worker:
            print(f"  Request {i+1} -> {worker.id} (load: {worker.current_load})")

    print("
" + "=" * 60)
    print("Multi-GPU example complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
