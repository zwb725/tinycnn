# 多 Runtime 架构

本项目最准确的描述是：在同一个部署主题下，有两条相关但分阶段推进的 backend 链路。它们共享打包思路和接口概念，但原始模型 artifact、runtime、验证平台和性能基线不能混为一谈。

```mermaid
flowchart LR
  subgraph A["链路 A：真实 E84 应用 / 后续板端链路"]
    A1["Vela 编译的 INT8 gesture model"] --> A2["TFLM / DeepCraft / IMAI runtime"]
    A2 --> A3["PSoC Edge E84 board"]
    A3 --> A4["UVC camera"]
    A4 --> A5["YUYV to RGB888"]
    A5 --> A6["Ethos-U55 inference"]
    A6 --> A7["Postprocess"]
    A7 --> A8["LCD display"]
  end

  subgraph B["链路 B：开放编译工具链"]
    B1["Custom TinyCNN"] --> B2["PyTorch torch.export"]
    B2 --> B3["PT2E INT8"]
    B3 --> B4["ExecuTorch EXIR"]
    B4 --> B5["TOSA lowering"]
    B5 --> B6["Vela compile"]
    B6 --> B7["ExecuTorch PTE"]
    B7 --> B8["Corstone-300 Ethos-U55 FVP"]
  end

  subgraph C["后续 tinycnn-edgi_talk 收尾"]
    C1["E84 BSP-specific ExecuTorch Runtime"] --> C2["Ethos-U55 board inference"]
    C2 --> C3["E84/FVP 1e-6 numerical comparison"]
  end

  M["共享工程层"] --> M1["Model manifest"]
  M --> M2["Lifecycle interface"]
  M --> M3["Target profile"]
  M --> M4["Code generation pattern"]
  M --> M5["Report format"]
  B7 --> C1
  B8 --> C3
```

## 共享内容

- Model manifest 可以描述 task、tensor shapes、quantization、target profile、artifact hash 和 validation platform。
- Lifecycle interface 可以统一 `init`、`get_input`、`run`、`get_output` 和 `deinit`。
- Target profile 可以记录 accelerator、memory mode 和 validation notes。
- Code generation 可以把模型资源打包成 embedded arrays 或 external storage。
- Reports 可以使用共同的 evidence-first 格式。

## 不共享 / 不可混用内容

- 原 `zwb725/tinycnn` 阶段使用 ExecuTorch PTE 和 Corstone-300 FVP；当时 E84 ExecuTorch Runtime port 是 BLOCKED/out of scope。
- 后续 `zwb725/tinycnn-edgi_talk` 阶段完成 BSP-specific E84 ExecuTorch Runtime 和真板推理。
- Model artifacts 不同：Vela/TFLite/IMAI resources 与 ExecuTorch PTE 不能直接替换。
- 不同模型、runtime 和平台的 latency 不能直接比较。
- FVP PMU counter 不是 E84 真板性能。
- `37 ms` 是 `Method::execute()` 端到端耗时，不是纯 NPU 延迟。
- E84/FVP 当前证明的是 `1e-6` 容差内数值一致，不是 Float Bit-Exact。