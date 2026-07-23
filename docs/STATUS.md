# 项目状态

本页按仓库阶段记录状态，避免把历史 BLOCKED 结论和后续完成结果混在一起。

## 第一阶段：`zwb725/tinycnn`

原始 TinyCNN 仓库完成模型、编译器、FVP 和 RT-AK 风格打包原型。

| 任务 | 状态 | 证据路径 | 说明 |
| --- | --- | --- | --- |
| Baseline SHA256 manifest | PASS | `tinycnn/reports/baseline_artifacts.sha256` | 已对受保护 baseline artifacts 记录 hash。 |
| Baseline summary | PASS | `tinycnn/reports/baseline_summary.md` | 包含模型、量化、delegate、Vela、FVP、已修复问题和链接警告。 |
| Default variant export/FVP | PASS | `tinycnn/build/variants/default/` | PTE 31712 bytes，FVP PASS。 |
| Size variant export/FVP | PASS | `tinycnn/build/variants/size/` | PTE 36432 bytes，FVP PASS。 |
| 64x64 受控实验 | PASS | `tinycnn/build/variants/input_64/` | 作为扩展对比已执行。 |
| Optimization CSV/report | PASS | `tinycnn/reports/optimization_results.csv`、`tinycnn/reports/vela_optimization_report.md` | 由 logs 和 metadata 汇总生成。 |
| 链接警告分析 | PASS | `tinycnn/reports/linker_layout_analysis.md` | 仅分析；未保留高风险链接脚本重写。 |
| RT-AK CLI 和 manifest | PASS | `rtak_plugin_executorch/rt_ai_tools/platforms/executorch_ethosu/` | CLI 校验 PTE、SHA、size 和 overwrite policy。 |
| Embedded PTE C array | PASS | `rtak_plugin_executorch/examples/tinycnn/generated/embedded/` | Demo validation 可重构原始 PTE bytes。 |
| QSPI resource mode | PASS | `rtak_plugin_executorch/examples/tinycnn/generated/qspi/` | PTE copy SHA 与 baseline 匹配。 |
| Kconfig/SConscript/backend 原型 | PASS | `rtak_plugin_executorch/backend_executorch/` | 原仓库阶段提供 target interface 和打包原型。 |
| pytest | PASS | `rtak_plugin_executorch/reports/test.log` | `13 passed`；capture 因本地 pytest temp-file 问题关闭。 |
| Demo validation | PASS | `rtak_plugin_executorch/reports/demo_validation.md` | manifest、SHA、embedded、qspi 和 backend files 已检查。 |
| 多 Runtime 架构 | PASS | `docs/multi_runtime_architecture.md`、`docs/09_multi_runtime_architecture.md` | 区分原 FVP/prototype 阶段和后续板端 Runtime 阶段。 |
| 生产级链接脚本清理 | BLOCKED | `tinycnn/reports/linker_layout_analysis.md` | 需要非小范围 PHDR/VMA/LMA 清理；不适合作为当时 optional patch。 |
| 原仓库 E84 ExecuTorch Runtime port | HISTORICAL_BLOCKED | `docs/08_rtak_backend_prototype.md` | 原仓库阶段曾为 BLOCKED/out of scope，后续已在 `tinycnn-edgi_talk` 完成。 |

## 第二阶段：`zwb725/tinycnn-edgi_talk`

后续仓库完成 E84 BSP、真实 ExecuTorch Runtime、Ethos-U55 真板推理和 FVP 数值对账。

仓库链接：

```text
https://github.com/zwb725/tinycnn-edgi_talk
```

最终报告路径：

```text
tinycnn-executorch/tinycnn/reports/e84_fvp_final_validation.md
```

| 任务 | 状态 | 证据路径 | 说明 |
| --- | --- | --- | --- |
| E84 BSP 集成 | PASS | `C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision` | BSP-specific 集成，不是通用生产级 RT-AK Backend。 |
| E84 ExecuTorch Runtime | PASS | `docs/12_first_inference_journey.md` | `Program::load`、`load_method`、tensor binding、`Method::execute()` 返回路径。 |
| Ethos-U55 真板推理 | PASS | `docs/12_first_inference_journey.md` | 真实串口日志输出 float bits 和 `[TinyCNN] inference PASS`。 |
| IRQ/RT-Thread Semaphore | PASS | `docs/12_first_inference_journey.md` | IRQ 38 返回路径让 `Method::execute()` 完成。 |
| E84/FVP Top-1 对账 | PASS | `tinycnn/reports/e84_fvp_final_validation.md` | E84 Top-1 `1`，FVP Top-1 `1`。 |
| 1e-6 数值一致性 | PASS | `scripts/validate_e84_fvp_output.py` | 最大绝对误差 `4.993568659e-07`，阈值 `1e-6`。 |
| Float Bit-Exact | NOT_VERIFIED | `tinycnn/reports/e84_fvp_final_validation.md` | FVP 日志只打印 decimal floats，不含完整 float bits。 |
| 真实数据集准确率 | NOT_APPLICABLE | `tinycnn/model.py` | TinyCNN 使用固定随机权重。 |
| 生产级稳定性 | NOT_VERIFIED | `docs/13_e84_fvp_final_validation.md` | 单一固定输入验证，不是压力测试。 |