# RT-AK ExecuTorch Backend Prototype

这个目录包含 TinyCNN ExecuTorch 的 target-side interface，以及后续 E84 BSP-specific runtime integration 需要的入口。

历史边界：在原 `zwb725/tinycnn` 阶段，这里只是目标侧接口原型；未启用 `RT_AI_EXECUTORCH_RUNTIME_READY` 时，C API 会返回明确的 not-implemented errors。后续 `zwb725/tinycnn-edgi_talk` 阶段已经完成 BSP-specific E84 Runtime 和真板推理。

当前已验证的后续范围包括：

- `Program::load` 和 method loading；
- allocator 和 tensor binding setup；
- Ethos-U delegate execution；
- IRQ 38 和 RT-Thread semaphore return；
- PSoC Edge E84 上单次固定 TinyCNN 推理；
- E84/FVP Top-1 与 `1e-6` 数值对账。

这不是通用生产级 RT-AK Backend。Float Bit-Exact、真实数据集准确率和生产级稳定性均未验证。