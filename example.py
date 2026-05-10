import meteorcl as mcl
import numpy as np
import time
from numba import njit
size = 65536 * 16
def gpu():
    ctx = mcl.MeteorCL(app_name="MeteorCL example")
    with open("shader.spv", "rb") as f:
        shader_code = f.read()
    pipeline = mcl.ComputePipeline(
        ctx,
        shader_code
    )

    input_data = np.arange(
        size,
        dtype=np.float32
    )

    buffer = ctx.create_storage_buffer(
        ctx,
        input_data.nbytes
    )

    buffer.upload(input_data)
    command_pool = ctx.create_command_pool()
    command_buffer = ctx.create_command_buffer(command_pool)
    batch = mcl.CommandBatch(ctx, command_buffer)
    fence = ctx.create_fence()
    descriptor_set = pipeline.allocate_descriptor_set()
    batch.bind_pipeline(pipeline)
    pipeline.update_descriptor_set(descriptor_set, buffer)
    batch.bind_descriptor(pipeline.pipeline_layout, descriptor_set)
    batch.dispatch(size) #warmup
    batch.queue_submit(fence)
    batch.wait_fence(fence, 10_000_000_000)
    batch.dispatch(size)
    start = time.time_ns()
    batch.wait_fence(fence, 10_000_000_000)
    result = buffer.get_result(
        np.float32,
        size
    )
    batch.end()
    print((time.time_ns() - start) / 1000_000)
    pipeline.destroy()
@njit([()])
def cpu():
    buf = []
    for i in range(size):
        buf.append(i*3)
if __name__ == "__main__":
    gpu()
    start = time.time_ns()
    cpu()
    print((time.time_ns() - start) / 1000_000)