# RT-AK ExecuTorch Backend 原型

## 目标

这个原型把已经验证过的 ExecuTorch PTE 打包进 RT-AK 风格部署流程。原 `zwb725/tinycnn` 阶段的目标是 PC 侧打包、manifest、embedded C array/QSPI resource 和 target interface，不是完成 E84 ExecuTorch Runtime port。

后续 `zwb725/tinycnn-edgi_talk` 阶段已经完成 BSP-specific E84 ExecuTorch Runtime、Ethos-U55 真板推理和 E84/FVP 数值对账。这个后续结果不能反过来改写原仓库阶段的历史事实，但应在文档中明确标注“后续已完成”。

## 结构

```text
rtak_plugin_executorch/
  rt_ai_tools/platforms/executorch_ethosu/
    cli.py
    deploy.py
    manifest.py
    pte_embed.py
  backend_executorch/
    include/rt_ai_executorch_backend.h
    src/rt_ai_executorch_backend.c
    src/rt_ai_executorch_runtime.cpp
    Kconfig
    SConscript
  examples/tinycnn/generated/
    embedded/
    qspi/
  tests/
  reports/
```

## Tools plugin 侧

CLI 会校验 PTE、计算 SHA256、记录 size、在没有 `--force` 时拒绝覆盖，并生成 manifest。它支持 `embedded`、`qspi`、`manifest-only` 和 `dry-run` 模式。

已验证命令模式：

```bash
PYTHONPATH=rtak_plugin_executorch python -m rt_ai_tools.platforms.executorch_ethosu.cli \
  --pte /home/zwb/work/ethosu_tinycnn/tinycnn/build/tinycnn_u55.pte \
  --project /home/zwb/work/ethosu_tinycnn/rtak_plugin_executorch/examples/tinycnn/generated/embedded \
  --model-name tinycnn \
  --input-shape 1,3,96,96 \
  --output-shape 1,4 \
  --target ethos-u55-128 \
  --load-mode embedded \
  --force
```

## Manifest

Manifest 使用 `classification_benchmark`、`ExecuTorch PTE`、`Corstone-300 Ethos-U55 FVP`、tensor shapes、PTE filename、size、SHA256、load mode、delegate counts 和明确限制。它不会把 TinyCNN 标成 gesture recognition，也不会声明真实数据集准确率。

## Embedded 和 QSPI 模式

Embedded 模式生成 16-byte aligned 的 `const uint8_t` C array 和头文件。QSPI 模式把 PTE 复制进 `resources/` 目录，并在 manifest 中记录相对 load path。

## Target Runtime 历史状态

原仓库阶段：

- 提供 Kconfig/SConscript 和 lifecycle functions。
- inference path 曾是明确的 not-implemented/stub 边界。
- 不声明 E84 真板执行。

后续 `tinycnn-edgi_talk` 阶段：

- 接入 `rt_ai_executorch_runtime.cpp`，完成 `Program::load`、method loading、allocator setup、tensor binding 和 `Method::execute()`。
- 增加 PSoC/E84 Ethos-U platform bridge，覆盖 IRQ 38 和 RT-Thread semaphore 返回。
- 真板串口输出 4 个 `float_bits`，`[TinyCNN] inference PASS`。
- E84/FVP Top-1 均为 `1`，最大绝对误差 `4.993568659e-07`，通过 `1e-6` 容差验收。

最终证据位于后续仓库：

```text
https://github.com/zwb725/tinycnn-edgi_talk
```

```text
tinycnn-executorch/docs/12_first_inference_journey.md
tinycnn-executorch/docs/13_e84_fvp_final_validation.md
tinycnn-executorch/tinycnn/reports/e84_fvp_final_validation.md
tinycnn-executorch/scripts/validate_e84_fvp_output.py
```

## 测试结果

`rtak_plugin_executorch/reports/test.log` 记录了原打包原型的 `13 passed`。E84/FVP 最终对账由后续仓库中的 `validate_e84_fvp_output.py` 和对应 unittest 覆盖。