# RT-AK ExecuTorch Backend

这个目录是 TinyCNN ExecuTorch artifact 的 generated target-side integration scaffolding。

历史边界：在原 `zwb725/tinycnn` 阶段，这个 generated backend 是接口原型；除非启用 `RT_AI_EXECUTORCH_RUNTIME_READY`，否则 C API 会返回明确的 not-implemented errors。后续 `zwb725/tinycnn-edgi_talk` 阶段已经完成 BSP-specific E84 Runtime 和真板推理。

当 `RT_AI_EXECUTORCH_RUNTIME_READY=n` 时，C API 仍是清晰的 not-implemented 边界。当 E84 BSP integration 中 `RT_AI_EXECUTORCH_RUNTIME_READY=y` 时，runtime path 使用 `rt_ai_executorch_runtime.cpp` 完成 `BufferDataLoader`、`Program::load()`、method metadata、planned-buffer allocation、`MemoryManager`、Arm Ethos-U delegate registration、tensor binding 和 `Method::execute()`。

这不是通用生产级 RT-AK Backend。Float Bit-Exact、真实数据集准确率和生产级稳定性均未验证。