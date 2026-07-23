# 项目总览

## 背景

这个 workspace 验证了一条自定义 TinyCNN 部署链路，覆盖 ExecuTorch、TOSA、Vela 和 Ethos-U55 FVP 目标。项目现在应按两个阶段理解：

1. `zwb725/tinycnn` 完成模型、PT2E、TOSA、Vela、PTE、FVP 和 RT-AK 风格打包原型。
2. `zwb725/tinycnn-edgi_talk` 完成 E84 BSP、真实 ExecuTorch Runtime、Ethos-U55 真板推理和 FVP 数值对账。

## 目标

- 构建自定义模型链路，而不是依赖 ExecuTorch 官方示例模型。
- 保留带 hash、日志和 FVP 证据的受保护 baseline。
- 用真实生成的 PTE 和日志比较 Vela 资源权衡。
- 创建 PC 侧 RT-AK 原型，把 PTE 打包成 manifest、embedded C 数组或 QSPI resource 模式。
- 记录后续 E84 BSP-specific Runtime 完成结果，但不把它夸大成通用生产级 RT-AK Backend。
- 明确记录已经验证的范围、历史 BLOCKED 状态和仍在范围外的事项。

## 已完成范围

| 项目 | 数值 / 状态 | 证据 |
| --- | --- | --- |
| 模型 | 自定义 TinyCNN，固定随机权重 | `tinycnn/model.py` |
| 参数量 | 23844 | `tinycnn/build/fp32_recheck.log` |
| 输入 / 输出 | `(1, 3, 96, 96)` -> `(1, 4)` | `tinycnn/reports/baseline_summary.md` |
| FP32 vs INT8 Top-1 | `1` vs `1` | `tinycnn/reports/quantization_report.md` |
| 固定输入最大绝对误差 | `0.00024946779012680054` | `tinycnn/reports/quantization_report.md` |
| Delegate | 1 个 subgraph，29 个 delegated EXIR nodes | `tinycnn/reports/delegation_report.md` |
| Vela 算子 | 7 个 NPU operators，0 个 CPU operators | `tinycnn/reports/delegation_report.md` |
| Baseline PTE | `tinycnn/build/tinycnn_u55.pte`，31696 bytes | `tinycnn/reports/baseline_artifacts.sha256` |
| FVP | embedded-PTE PASS，QSPI `--data` PASS | `tinycnn/reports/fvp_validation_report.md` |
| E84 ExecuTorch Runtime | 后续 `tinycnn-edgi_talk` PASS | `tinycnn-executorch/tinycnn/reports/e84_fvp_final_validation.md` |
| E84/FVP 数值对账 | PASS | `tinycnn/reports/e84_fvp_final_validation.md` |

## 未完成 / 边界

- 原 `zwb725/tinycnn` 阶段不包含完成的 PSoC Edge E84 ExecuTorch Runtime；这在历史阶段是正确的 BLOCKED/out-of-scope 状态。
- 后续 `zwb725/tinycnn-edgi_talk` 已完成 BSP-specific E84 Runtime 和一次真板推理。
- E84/FVP 证明的是 `1e-6` 容差内数值一致，不是 Float Bit-Exact。
- `37 ms` 是 `Method::execute()` 端到端耗时，不是纯 NPU 延迟。
- 不声称 TinyCNN 有真实手势识别准确率；它使用固定随机权重，只用于编译器和部署链路验证。
- 链接警告已经分析，但没有按生产固件布局清理。
- 生产级稳定性未验证。

## 架构

```mermaid
flowchart LR
  A["TinyCNN 固定随机权重"] --> B["torch.export"]
  B --> C["PT2E INT8 calibration / convert"]
  C --> D["Ethos-U partitioner"]
  D --> E["TOSA"]
  E --> F["Vela"]
  F --> G["ExecuTorch PTE"]
  G --> H["Cortex-M55 FVP runner"]
  H --> I["Corstone-300 Ethos-U55 FVP"]
  G --> J["RT-AK 打包原型"]
  J --> K["manifest / embedded C array / QSPI resource"]
  K --> L["后续 tinycnn-edgi_talk E84 BSP-specific Runtime"]
  L --> M["E84/FVP 1e-6 数值对账"]
```