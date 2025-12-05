# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import time

import numpy as np
import pytest
from cuda.core.experimental import Device, LaunchConfig, LegacyPinnedMemoryResource, Program, launch


@pytest.mark.performance
def test_kernel_launch_performance_regression(init_cuda):
    """Test that kernel launch performance doesn't regress.

    This test measures the overhead of launching a minimal empty kernel
    to detect any regressions in the kernel launch path.
    """
    device = Device()
    stream = device.create_stream()

    kernel_code = """
    extern "C" __global__ void empty_kernel() {
        // No operations, just measure launch overhead
    }
    """

    prog = Program(kernel_code, "c++")
    obj = prog.compile("cubin")
    kernel = obj.get_kernel("empty_kernel")

    num_launches = 1000
    config = LaunchConfig(grid=1, block=1)

    start = time.perf_counter()
    for _ in range(num_launches):
        launch(stream, config, kernel)
    stream.sync()
    end = time.perf_counter()

    avg_launch_time_us = (end - start) * 1e6 / num_launches

    # Fail if average launch time exceeds threshold (50 microseconds)
    # This threshold is calibrated for A100 GPU hardware
    # See PERFORMANCE_THRESHOLDS.md for details on threshold selection
    assert avg_launch_time_us < 50, f"Kernel launch too slow: {avg_launch_time_us:.2f}us > 50us"


@pytest.mark.performance
def test_memory_transfer_performance_regression(init_cuda):
    """Test that memory transfer performance doesn't regress.

    This test measures host-to-device memory transfer bandwidth for
    various buffer sizes to detect any regressions in the memory
    transfer path.
    """
    device = Device()
    stream = device.create_stream()

    # Test different transfer sizes with corresponding bandwidth thresholds (GB/s)
    # Thresholds are calibrated for A100 GPU with PCIe Gen4
    # See PERFORMANCE_THRESHOLDS.md for details on threshold selection
    test_cases = [
        (1024, 0.1),  # 1KB - small transfers have high overhead, low effective bandwidth
        (1024 * 1024, 5),  # 1MB - medium transfers
        (64 * 1024 * 1024, 10),  # 64MB - large transfers should achieve higher bandwidth
    ]

    pinned_mr = LegacyPinnedMemoryResource()

    for size, threshold in test_cases:
        # Allocate pinned host memory and device memory
        host_buffer = pinned_mr.allocate(size)
        device_buffer = device.allocate(size, stream=stream)

        # Initialize host data
        host_array = np.from_dlpack(host_buffer).view(np.uint8)
        host_array[:] = np.random.randint(0, 256, size, dtype=np.uint8)

        # Adjust iterations based on size to keep test time reasonable
        num_iterations = max(1, 100 // max(1, size // (1024 * 1024)))

        # Warm up
        device_buffer.copy_from(host_buffer, stream=stream)
        stream.sync()

        # Benchmark host-to-device transfer
        start = time.perf_counter()
        for _ in range(num_iterations):
            device_buffer.copy_from(host_buffer, stream=stream)
        stream.sync()
        end = time.perf_counter()

        bytes_transferred = size * num_iterations
        bandwidth_gb_s = bytes_transferred / (end - start) / 1e9

        # Clean up
        host_buffer.close()
        device_buffer.close()

        size_str = f"{size // 1024}KB" if size < 1024 * 1024 else f"{size // (1024 * 1024)}MB"
        assert bandwidth_gb_s > threshold, (
            f"Host-to-device transfer too slow for {size_str}: {bandwidth_gb_s:.2f} GB/s < {threshold} GB/s"
        )
