"""
Profile a sequential forward pass of a single Mamba block at increasing block sizes
"""
from pathlib import Path
import torch
import torch_tpu
from torch.tpu.profiler import TpuProfilerConfig
from mamba_ssm import Mamba
from mamba_ssm.utils.generation import InferenceParams

log_dir = "./profiles/mamba"

seed = 42
torch.manual_seed(seed)

with torch.no_grad():
    batch, length, dim = 32, 128, 16
    x = torch.randn(batch, length, dim).to("tpu")
    model = Mamba(
        # This module uses roughly 3 * expand * d_model^2 parameters
        d_model=dim, # Model dimension d_model
        d_state=16,
        d_conv=4,    # Local convolution width
        expand=2,
        use_fast_path=False,
        layer_idx=0).to("tpu")
    
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.TPU
        ],
        experimental_config=TpuProfilerConfig(
            run_dir=Path(log_dir),
            host_tracer_level=2,
            device_tracer_level=2,
            python_tracer_level=0
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(log_dir)
    ) as prof:
        for step in range(10):
            with torch.profiler.record_function(f"mamba_seq_encode"):
                output = model(x)
            prof.step()
        torch.accelerator.synchronize()
