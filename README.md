# Ethos-U TinyCNN ExecuTorch 部署

## 1. 项目摘要

本仓库 `zwb725/tinycnn` 完成 TinyCNN ExecuTorch + Ethos-U55 的第一阶段验证：自定义 TinyCNN、PT2E INT8、TOSA/Vela、PTE 生成、Cortex-M55 runner 构建、Corstone-300 Ethos-U55 FVP 执行，以及 RT-AK 风格 PTE 打包原型。

E84 真板 Runtime 属于第二阶段，已在后续仓库 `zwb725/tinycnn-edgi_talk` 中完成：

```text
https://github.com/zwb725/tinycnn-edgi_talk
```

最终验收报告路径：

```text
tinycnn-executorch/tinycnn/reports/e84_fvp_final_validation.md
```

TinyCNN 是固定随机权重的分类 benchmark，不是真实手势识别模型。本项目不声明真实数据集准确率、Float Bit-Exact 或生产级稳定性。

## 2. 阶段状态

| 阶段 | 范围 | 状态 | 证据 |
| --- | --- | --- | --- |
| 第一阶段：`zwb725/tinycnn` | 模型、PT2E、TOSA、Vela、PTE、FVP、RT-AK 打包原型 | PASS | `tinycnn/reports/*.md`、`docs/STATUS.md` |
| 第一阶段历史边界 | E84 ExecuTorch Runtime port | 当时 BLOCKED / out of scope | `docs/08_rtak_backend_prototype.md` |
| 第二阶段：`zwb725/tinycnn-edgi_talk` | E84 BSP、真实 ExecuTorch Runtime、Ethos-U55 真板推理、FVP 数值对账 | PASS | `tinycnn-executorch/tinycnn/reports/e84_fvp_final_validation.md` |

## 3. 当前最终状态

| 项目 | 状态 |
| --- | --- |
| PT2E INT8 | PASS |
| TOSA/Vela | PASS |
| FVP | PASS |
| PTE C 数组 | PASS |
| E84 ExecuTorch Runtime | PASS in `tinycnn-edgi_talk` |
| Ethos-U55 真板推理 | PASS in `tinycnn-edgi_talk` |
| IRQ/RT-Thread Semaphore | PASS in `tinycnn-edgi_talk` |
| E84/FVP Top-1 对账 | PASS |
| 1e-6 数值一致性 | PASS |
| Float Bit-Exact | 未验证 |
| 真实数据集准确率 | 不适用 |
| 生产级稳定性 | 未验证 |

## 4. 已确认数值

| 项目 | 值 |
| --- | --- |
| PTE 大小 | `31696 bytes` |
| ExecuTorch Header | `ET12` |
| FNV-1a32 | `0xdc0bdb6e` |
| SHA256 | `5523dd345ee3b99dab80a454cb039f79d4484d3c19a4d1700332959d50b654c2` |
| FVP 输出 | `[-0.020373, 0.067080, -0.059627, 0.062111]` |
| E84 float bits | `0xbca6e43b`, `0x3d896156`, `0xbd743b44`, `0x3d7e6867` |
| E84 解码输出 | `[-0.0203725006, 0.0670801848, -0.0596268326, 0.0621112846]` |
| E84 Top-1 / FVP Top-1 | `1` / `1` |
| 最大绝对误差 | `4.993568659e-07` |
| 验收阈值 | `1e-6` |
| 最终结论 | `TINYCNN_E84_FVP_FINAL_COMPARE=PASS` |

## 5. 环境版本

- WSL2 Ubuntu
- Python virtual environment：`/home/zwb/work/ethosu_tinycnn/.venv`
- ExecuTorch checkout：`/home/zwb/work/ethosu_tinycnn/executorch`
- ExecuTorch：`v1.3.1`
- PyTorch：`2.13.0+cpu`
- Vela：`5.0.0`
- Arm GNU Toolchain：`15.2.Rel1`
- 目标：`ethos-u55-128`
- 验证 FVP：`FVP_Corstone_SSE-300_Ethos-U55`

## 6. 环境初始化

```bash
cd /home/zwb/work/ethosu_tinycnn
source .venv/bin/activate
source executorch/examples/arm/arm-scratch/setup_path.sh
```

## 7. 导出命令

受保护的 baseline PTE 是 `tinycnn/build/tinycnn_u55.pte`。重新运行原始 baseline exporter 可能覆盖它，因此可复现的优化实验使用独立目录：

```bash
python -m tinycnn.export_variants --variant default --input-size 96
python -m tinycnn.export_variants --variant size --input-size 96 --optimise Size
python -m tinycnn.export_variants --variant input_64 --input-size 64
```

## 8. FVP 运行命令

```bash
FVP_Corstone_SSE-300_Ethos-U55 \
  -C ethosu.num_macs=128 \
  -C mps3_board.visualisation.disable-visualisation=1 \
  -C mps3_board.telnetterminal0.start_telnet=0 \
  -C mps3_board.uart0.out_file="-" \
  -C mps3_board.uart0.shutdown_on_eot=1 \
  -C cpu0.semihosting-enable=1 \
  -a /home/zwb/work/ethosu_tinycnn/tinycnn/build/variants/default/runner/arm_executor_runner \
  --timelimit 120
```

QSPI 模式使用 `--pte=0x38000000` 构建 runner，并在 FVP 命令中额外加入 `--data /home/zwb/work/ethosu_tinycnn/tinycnn/build/tinycnn_u55.pte@0x38000000`。

## 9. RT-AK Backend CLI 示例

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

## 10. 已知限制

- 第一阶段的 E84 Runtime port 曾为 BLOCKED；后续已在 `tinycnn-edgi_talk` 中完成 BSP-specific Runtime。
- E84/FVP 证明的是 `1e-6` 容差内数值一致，不是 Float Bit-Exact。
- E84 日志中的 `37 ms` 是 `Method::execute()` 端到端耗时，不是纯 NPU 延迟。
- TinyCNN 没有数据集准确率结论。
- 本项目不声明通用生产级 RT-AK Backend。
- 生产级稳定性未验证。

## 11. 文档索引

- `docs/00_project_overview.md`
- `docs/01_tinycnn_model.md`
- `docs/02_executorch_pt2e_pipeline.md`
- `docs/03_tosa_vela_delegation.md`
- `docs/04_fvp_runner_validation.md`
- `docs/05_fvp_debugging_cases.md`
- `docs/06_vela_optimization.md`
- `docs/07_linker_layout_analysis.md`
- `docs/08_rtak_backend_prototype.md`
- `docs/09_multi_runtime_architecture.md`
- `docs/10_resume_and_interview.md`
- `docs/10_reproduce_guide.md`
- `docs/STATUS.md`
- `tinycnn/reports/e84_fvp_final_validation.md`