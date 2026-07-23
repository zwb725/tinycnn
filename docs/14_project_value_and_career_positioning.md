# TinyCNN ExecuTorch Ethos-U55 项目价值与求职定位深度分析

> 分析日期：2026-07-23  
> 分析方式：只读、证据驱动。除本文档外，不修改任何已有源码、配置、模型、PTE、Linker Script、构建脚本或已有 Markdown。

## 0. 结论速览

这个项目最有价值的不是 TinyCNN 模型本身，而是把一个自定义 PyTorch TinyCNN 通过 `torch.export -> PT2E INT8 -> ExecuTorch EXIR -> Ethos-U partition -> TOSA -> Vela -> PTE`，再连接到 PSoC Edge E84 CM55 + Ethos-U55 的 RT-Thread BSP，最终获得真板 `Method::execute()` 返回、串口 float bits、FVP 数值对账 PASS 的跨层闭环。

需要严格限定：它可以称为“固定随机权重 TinyCNN 的端侧部署验证闭环”，不能称为生产级 AI 产品闭环；它没有证明真实数据集准确率、真实摄像头输入链路、Float Bit-Exact、纯 NPU 37 ms 延迟、长期稳定性或通用多模型 RT-AK Backend。

最适合在简历中服务的方向是：端侧 AI 部署、NPU Runtime / NN SDK、嵌入式 AI 软件、带 C++ 工程化的工业视觉部署。对机器人感知算法、6D 位姿、点云、机械臂抓取、Linux Camera/V4L2/BSP 的帮助是“迁移价值”，不是直接证明。

## 1. 证据范围

### 1.1 已分析的关键目录

- `C:\tinycnn\README.md`
- `C:\tinycnn\tinycnn-executorch\README.md`
- `C:\tinycnn\tinycnn-executorch\docs\`
- `C:\tinycnn\tinycnn-executorch\tinycnn\model.py`
- `C:\tinycnn\tinycnn-executorch\tinycnn\export_ethosu.py`
- `C:\tinycnn\tinycnn-executorch\tinycnn\export_variants.py`
- `C:\tinycnn\tinycnn-executorch\tinycnn\reports\`
- `C:\tinycnn\tinycnn-executorch\scripts\validate_e84_fvp_output.py`
- `C:\tinycnn\tinycnn-executorch\rtak_plugin_executorch\backend_executorch\`
- `C:\tinycnn\tinycnn-executorch\rtak_plugin_executorch\rt_ai_tools\`
- `C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\applications\rt_ai_tinycnn_executorch\`
- `C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\board\linker_scripts\link.ld`
- `C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\.config`
- `C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\rtconfig.h`
- `C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\tinycnn_scons_build.log`
- `C:\tinycnn\edgi-talk-m33led\README.md`

### 1.2 证据分级

| 类型 | 含义 | 本文用法 |
| --- | --- | --- |
| 仓库事实 | 源码、日志、报告、配置、构建产物可直接证明 | 用“证据”列出路径和关键行/函数/日志 |
| 工程推断 | 从事实合理推出的能力价值 | 显式标注“工程推断”，不当成直接事实 |
| 尚未证明 | 仓库现有材料不足以支持 | 主动列出，简历和面试中避免夸大 |

## 2. 仓库事实、工程推断和尚未证明

### 2.1 仓库事实

| 事实 | 证据 |
| --- | --- |
| 顶层仓库包含 M33 BSP、M55/E84 BSP、TinyCNN ExecuTorch 三部分 | `README.md`；`edgi-talk-m33led/`；`Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision/`；`tinycnn-executorch/` |
| TinyCNN 是固定随机权重的部署链验证网络，不是真实业务模型 | `tinycnn-executorch/README.md`；`docs/01_tinycnn_model.md`；`tinycnn/model.py:72-83` |
| 模型输入 `[1,3,96,96]`，输出 `[1,4]`，参数量 `23844` | `tinycnn/model.py:7-69`；`docs/01_tinycnn_model.md`；`tinycnn/reports/baseline_summary.md` |
| 导出链使用 `torch.export`、PT2E、EthosUQuantizer、EthosUPartitioner、TOSA/Vela、PTE 保存 | `tinycnn/export_ethosu.py:250-453`；`tinycnn/export_variants.py:283-347`；`docs/02_executorch_pt2e_pipeline.md` |
| PT2E INT8 固定输入 Top-1 与 FP32 都为 `1`，最大误差 `0.00024946779012680054` | `tinycnn/reports/quantization_report.md` |
| ExecuTorch delegation 为 1 个子图、29 个 delegated EXIR nodes；Vela 内 `CPU operators = 0`、`NPU operators = 7` | `tinycnn/reports/delegation_report.md`；`docs/03_tosa_vela_delegation.md` |
| 基线 PTE 大小 `31696 bytes`，Header 为 `ET12`，SHA256 为 `5523dd345ee3b99dab80a454cb039f79d4484d3c19a4d1700332959d50b654c2` | `tinycnn/reports/baseline_artifacts.sha256`；`tinycnn/reports/e84_fvp_final_validation.md`；`docs/13_e84_fvp_final_validation.md` |
| FVP embedded-PTE 与 QSPI `--data` 两种加载方式均有 PASS 日志 | `docs/04_fvp_runner_validation.md`；`tinycnn/reports/fvp_validation_report.md`；`tinycnn/reports/fvp_e84_final_compare.log` |
| E84 真板日志显示 `Program::load`、`method=forward`、planned buffer、输入输出绑定、`Method::execute()` 返回和 `[TinyCNN] inference PASS` | `docs/12_first_inference_journey.md:22-58`；`tinycnn/reports/e84_first_inference_serial.log` |
| E84 与 FVP Top-1 都为 `1`，四个输出在 `1e-6` 内一致，最大误差 `4.993568659e-07` | `tinycnn/reports/e84_fvp_final_validation.md`；`scripts/validate_e84_fvp_output.py`；`tests/test_validate_e84_fvp_output.py` |
| 37 ms 是 `Method::execute()` 从 pre-call tick 到 post-call tick 的端到端耗时，不是纯 NPU 时间 | `docs/12_first_inference_journey.md:55`；`tinycnn/reports/e84_first_inference_serial.log` |
| E84 平台层接入了 Ethos-U IRQ、RT-Thread semaphore、mutex、cache clean/invalidate、U55 上电/反初始化 | `Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision/applications/rt_ai_tinycnn_executorch/rt_ai_executorch_ethosu_psoc.c:112-418` |
| E84 `.config`/`rtconfig.h` 启用了 `USE_EXECUTORCH_TINYCNN`、embedded PTE、Runtime ready、method/temp pool、IRQ priority、cache range | `.config:1309-1314`；`rtconfig.h:404-417` |
| SConscript 直接编译 Runtime、Ethos-U 平台适配、`register_prim_ops.cpp` 和 `RegisterCodegenUnboxedKernels_0.cpp`，并链接 ExecuTorch/Ethos-U 静态库 | `applications/rt_ai_tinycnn_executorch/SConscript:74-153` |
| Linker Script 将 `.got/.got.plt` 收入 `.data`，并通过 copy table 从 NVM 拷贝到 DTCM | `board/linker_scripts/link.ld:239-288`；`board/linker_scripts/link.ld:341-393` |
| M33 LED 工程证明多核启动链背景，但不是 TinyCNN/Ethos-U55 推理证据 | `edgi-talk-m33led/README.md` |

### 2.2 工程推断

| 工程推断 | 推断依据 | 求职价值 |
| --- | --- | --- |
| 该项目能证明较强的端侧 AI 系统工程能力 | 编译链、PTE artifact、RT-Thread runtime、Ethos-U IRQ、真板/FVP 对账形成跨层闭环 | 端侧 AI 部署、嵌入式 AI、NPU Runtime 岗位可重点讲 |
| 该项目比“调用现成推理 API”更深入 | 代码中手动管理 `Program::load`、`MethodMeta`、planned buffers、`MemoryManager`、tensor binding 和 `Method::execute()` | 面试中可体现 Runtime 生命周期和内存意识 |
| 该项目对工业视觉部署岗位有较高价值，但不是工业视觉算法项目 | 它有模型编译、板端部署、数值验证；没有真实图像数据、相机输入 TinyCNN 链路或检测/分割任务 | 简历应写“视觉模型端侧部署验证”，不要写“工业视觉算法精度优化” |
| IRQ/Semaphore/cache 适配可迁移到其他 NPU/SoC 平台的异构执行问题 | Ethos-U core driver 与 RT-Thread 的等待/唤醒、cache 维护和电源初始化 | 对 RKNN、TensorRT、Jetson、BM1688 的 runtime 调试思路有迁移价值 |
| 链接和 `.got` 问题具有较高区分度 | 静态注册 TU、库顺序、GOT copy、vtable/全局指针异常都属于真实嵌入式 C++ 坑 | 对 BSP、Toolchain、嵌入式 C++ 岗位比普通 demo 更有说服力 |

### 2.3 尚未证明

- 未证明真实数据集准确率。
- 未证明 TinyCNN 是真实业务模型或真实手势识别模型。
- 未证明多模型、动态输入、动态 shape 或通用模型替换能力。
- 未证明真实摄像头输入进入 TinyCNN ExecuTorch 链路。
- 未证明 Float Bit-Exact；FVP 日志只有六位小数文本，E84 才打印 float bits。
- 未证明 `37 ms` 是纯 Ethos-U55 NPU 延迟。
- 未证明生产级长期稳定性、错误恢复、掉电恢复或压力测试。
- 未证明功耗、温度、长期内存碎片、峰值内存曲线。
- 未证明通用生产级 RT-AK ExecuTorch Backend 已完成。
- 未证明与 RKNN、TensorRT、Jetson、BM1688、ROS 2、点云、6D 位姿或机械臂抓取的直接项目经验。

## 3. 模型编译链分析

### 3.1 真实链路

```text
TinyCNN
-> torch.export
-> PT2E INT8
-> ExecuTorch EXIR
-> Ethos-U Partition
-> TOSA
-> Vela
-> PTE
```

| 环节 | 仓库事实 | 证据 |
| --- | --- | --- |
| TinyCNN | `TinyCNN` 使用 3 个 Conv/ReLU、AdaptiveAvgPool、Linear，输入 `[1,3,96,96]`，输出 `[1,4]` | `tinycnn/model.py:7-69` |
| 固定随机权重/输入 | `torch.manual_seed(20260716)`，example input 同样固定 seed | `tinycnn/model.py:72-83` |
| `torch.export` | 导出 FP32 program 与量化后 program | `tinycnn/export_ethosu.py:307-316`；`:405-413` |
| PT2E INT8 | `prepare_pt2e`、32 个校准样本、`convert_pt2e` | `tinycnn/export_ethosu.py:250-362`；`tinycnn/reports/quantization_report.md` |
| Ethos-U compile spec | `EthosUCompileSpec`，target `ethos-u55-128` | `tinycnn/export_ethosu.py:319-324`；`README.md` |
| Partition/lowering | `EthosUPartitioner` + `to_edge_transform_and_lower` | `tinycnn/export_ethosu.py:413-432` |
| PTE 保存 | `to_executorch` 后 `save_pte_program` 写 `.pte` | `tinycnn/export_ethosu.py:439-453` |
| Vela 变体 | default、Size、input_64 记录 PTE/SRAM/Flash/FVP | `tinycnn/reports/vela_optimization_report.md`；`optimization_results.csv` |

### 3.2 Vela 产物验证层级

仓库事实：Vela 验证不是只看生成文件存在，而是记录了 delegation、Vela summary、PTE 大小、FVP 运行结果和输出向量。default/size/input_64 三个变体均为 FVP PASS。

证据：

- `tinycnn/reports/delegation_report.md`
- `tinycnn/reports/vela_optimization_report.md`
- `tinycnn/reports/optimization_results.csv`
- `tinycnn/reports/fvp_validation_report.md`

工程推断：这能证明候选人知道 Vela 编译结果要回到 runner/FVP 验证，而不是停在“生成 `.tosa`/`.npz`/`.pte` 文件”。

### 3.3 `CPU operators = 0`、`NPU operators = 7` 能证明什么

仓库事实：`delegation_report.md` 记录 29 个 delegated EXIR nodes、3 个 non-delegated boundary nodes；同一报告说明 Vela delegated network 内部为 `CPU operators = 0`、`NPU operators = 7`。

正确解释：

- `29` 是 ExecuTorch graph partition 视角，包括量化/反量化、卷积、ReLU、pool、linear、view 等图节点。
- `7` 是 Vela lower/fusion 后的 NPU operator 数。
- `CPU operators = 0` 只能说明 Vela 编译后的 delegated command stream 内没有 Vela CPU fallback。
- 它不能证明整个 ExecuTorch 程序没有任何 CPU 边界节点，也不能证明真实应用全流程完全由 NPU 执行。

### 3.4 PTE 大小、Header、Hash 的工程价值

仓库事实：E84 artifact check 验证 PTE size `31696`、ET12 header、FNV-1a32 `0xdc0bdb6e`；最终报告还记录 SHA256。

证据：

- `rtak_plugin_executorch/backend_executorch/src/rt_ai_executorch_backend.c:86-108`、`:458-520`
- `docs/12_first_inference_journey.md:83-101`
- `tinycnn/reports/e84_fvp_final_validation.md`

工程价值：

- 长度验证发现 C 数组截断、资源切换错误或错误 PTE。
- Header 验证确认读到的是 ExecuTorch PTE，而不是随机 flash/rodata。
- FNV-1a32 适合板端快速校验。
- SHA256 适合 PC 侧/仓库级 artifact 追踪。

### 3.5 FVP 与真板分别解决的问题

| 验证 | 解决的问题 | 不能解决的问题 |
| --- | --- | --- |
| FVP | 证明 PTE 能被 Corstone-300 Ethos-U55 runner 加载、delegation 执行、输出可复现；可拿 PMU/FVP 输出做对账基线 | 不能代表 PSoC Edge E84 板端 IRQ、电源、cache、RTOS、真实耗时 |
| E84 真板 | 证明 BSP 中 ExecuTorch Runtime、Ethos-U55 core driver、IRQ 38、RT-Thread semaphore 和内存布局能实际跑通 | 不能证明 FVP bit-exact、长期稳定性、真实数据集准确率或纯 NPU 性能 |

### 3.6 为什么“成功生成 PTE”不等于“完成端侧部署”

仓库事实显示，PTE 生成之后仍然经历了：C array 嵌入、SCons 静态库引入、注册 TU 保留、库顺序修复、`.got` 进入 `.data`、copy table、platform init、IRQ/semaphore、cache 维护、`Method::execute()` 返回、串口输出和 FVP/E84 对账。

工程推断：端侧部署的难点在“artifact 与目标系统的生命周期、内存、驱动和验证闭环”，不是单个模型文件转换。

## 4. ExecuTorch Runtime 分析

### 4.1 Runtime 生命周期证据

| 链路节点 | 代码证据 |
| --- | --- |
| C ABI 生命周期 | `rt_ai_executorch_backend.h:24-28` 定义 `init/get_input/run/get_output/deinit` |
| embedded PTE resolve | `rt_ai_executorch_backend.c:49-83` |
| artifact check | `rt_ai_executorch_backend.c:86-108`、`:458-520` |
| board command `tinycnn_run` | `rt_ai_executorch_backend.c:215-351` |
| loop command | `rt_ai_executorch_backend.c:374-456` |
| C++ RuntimeContext | `rt_ai_executorch_runtime.cpp:117-175` |
| static method/temp pools | `rt_ai_executorch_runtime.cpp:69-72`；`rtconfig.h:410-411` |
| `runtime_init` | `rt_ai_executorch_runtime.cpp:552` |
| Ethos-U delegate 注册 | `rt_ai_executorch_runtime.cpp:233-235`、`:559-564` |
| `BufferDataLoader` | `rt_ai_executorch_runtime.cpp:124`、`:566` |
| `Program::load` | `rt_ai_executorch_runtime.cpp:568-575` |
| `MethodMeta` | `rt_ai_executorch_runtime.cpp:594-607` |
| planned buffers | `rt_ai_executorch_runtime.cpp:615-646` |
| `MemoryManager` | `rt_ai_executorch_runtime.cpp:647-650` |
| `load_method` | `rt_ai_executorch_runtime.cpp:652-660` |
| input binding | `rt_ai_executorch_runtime.cpp:237-279` |
| output binding | `rt_ai_executorch_runtime.cpp:426-460` |
| `Method::execute()` | `rt_ai_executorch_runtime.cpp:691-719` |
| deinit | `rt_ai_executorch_runtime.cpp:733-738` |

### 4.2 能证明的 C++ Runtime 能力

仓库事实：Runtime 不是简单 `infer()` API 调用，而是在 MCU/RTOS 环境里显式管理 ExecuTorch 对象生命周期、placement-new slot、静态内存池、planned buffer、输入输出 Tensor 地址、错误码映射、日志和 deinit。

工程推断：这证明候选人具备以下能力：

- 能读懂并移植 C++ 推理 Runtime 到 C/RTOS ABI。
- 能处理无动态大堆内存环境中的 allocator/pool 设计。
- 能区分 Program 加载、Method 加载、Method 执行三层语义。
- 能把 Runtime 错误映射到 RT-Thread/应用层错误码。
- 能通过日志定位卡在 `execute` 前、`execute` 内还是返回后。

### 4.3 与只会调用现成推理 API 的区别

普通 API 调用通常只体现“会准备输入、调用模型、取输出”。本项目多做了：

- 手动加载 PTE 字节流到 ExecuTorch Program。
- 从 Program 中读取 method name 与 method meta。
- 依据 `num_memory_planned_buffers()` 分配 planned buffer。
- 组合 `MemoryAllocator`、`HierarchicalAllocator`、`MemoryManager`。
- 管理 `get_inputs/get_outputs` 返回的 Tensor buffer。
- 处理 Delegate 注册、Ethos-U 平台初始化和 deinit。
- 在 `Method::execute()` 边界打点并验证返回路径。

### 4.4 平台无关层与 PSoC Edge 平台层

| 层次 | 文件 | 说明 |
| --- | --- | --- |
| 平台相对无关 | `rtak_plugin_executorch/backend_executorch/include/rt_ai_executorch_backend.h` | C ABI 生命周期定义 |
| 平台相对无关 | `rtak_plugin_executorch/backend_executorch/src/rt_ai_executorch_backend.c` | embedded PTE resolve、board command、artifact check、C ABI 调用 |
| 平台相对无关但依赖 ExecuTorch/RT-Thread | `rtak_plugin_executorch/backend_executorch/src/rt_ai_executorch_runtime.cpp` | Program/Method/Allocator/Tensor/Execute 生命周期 |
| PSoC Edge 平台层 | `Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision/applications/rt_ai_tinycnn_executorch/rt_ai_executorch_ethosu_psoc.c` | U55 base address、IRQ 38、PDL、NVIC、Cy_SysEnableU55、cache、RT-Thread IPC |
| PSoC Edge 构建层 | `applications/rt_ai_tinycnn_executorch/SConscript`、`.config`、`rtconfig.h`、`link.ld` | 库路径、注册 TU、内存布局和配置项 |

### 4.5 Runtime 通用性边界

当前 Runtime 对 TinyCNN 的约束明显：默认 embedded PTE、固定 `RT_AI_TINYCNN_EXPECTED_PTE_SIZE`/FNV、当前日志验证一输入一输出、single method `forward`、planned buffers 上限 8、IO tensor 上限 4。它是“TinyCNN/E84 BSP-specific runtime path”，不是已经泛化为任意模型、任意平台、任意输入输出布局的生产后端。

## 5. Ethos-U55 平台适配分析

### 5.1 核心平台链路

仓库事实：`rt_ai_executorch_ethosu_psoc.c` 直接包含 `cy_pdl.h`、`ethosu_driver.h`、`system_edge.h`，实现 Ethos-U core driver 需要的 RTOS/平台钩子。

| 能力点 | 代码证据 |
| --- | --- |
| RT-Thread mutex | `ethosu_mutex_create/destroy/lock/unlock`，`rt_mutex_create/take/release`，`rt_ai_executorch_ethosu_psoc.c:112-145` |
| RT-Thread semaphore | `ethosu_semaphore_create/take/give`，`rt_sem_create/take/release`，`:148-190` |
| timeout 转 tick | `rt_ai_executorch_ethosu_timeout_to_ticks`，`:84-110` |
| D-cache whole/range 维护 | `SCB_CleanDCache`、`SCB_CleanInvalidateDCache`、`SCB_InvalidateDCache_by_Addr`、`SCB_CleanDCache_by_Addr`，`:195-337` |
| IRQ handler | `rt_ai_executorch_ethosu_irq_handler -> ethosu_irq_handler`，`:340-345` |
| IRQ 注册/使能 | `Cy_SysInt_Init`、`NVIC_ClearPendingIRQ`、`NVIC_EnableIRQ`，`:365-379` |
| U55 上电 | `Cy_SysEnableU55(true)`，`:380` |
| `ethosu_init` | base `U550_BASE`，`:382-387` |
| deinit | `NVIC_DisableIRQ`、`ethosu_soft_reset`、`ethosu_deinit`、`Cy_SysEnableU55(false)`，`:403-418` |

### 5.2 为什么这不是普通算法项目

普通算法项目的核心证据通常是训练、指标、模型结构、loss、mAP/accuracy。本项目的核心证据是：模型 artifact 能否被 Runtime 正确加载，NPU delegate 是否真的执行，IRQ 是否能唤醒等待线程，cache 是否正确维护，C++ 静态对象和 GOT 是否在启动复制后有效。这些都属于端侧系统软件问题。

工程推断：它对 NPU Runtime、NN SDK、SoC SDK、嵌入式 AI 软件岗位的匹配度高于对纯算法研究岗位的匹配度。

### 5.3 IRQ 与 Semaphore 闭环说明

仓库事实：真板日志从 `execute start` 到 `execute done status=0`，文档说明最后卡点在 `Method::execute()` 内，NPU 写命令后需要 IRQ 38，BSP 侧用 RT-Thread semaphore 接回 core driver 等待路径。

证据：

- `docs/12_first_inference_journey.md:136-152`
- `rt_ai_executorch_ethosu_psoc.c:148-190`
- `rt_ai_executorch_ethosu_psoc.c:340-379`
- `tinycnn/reports/e84_first_inference_serial.log`

工程推断：这证明候选人能处理异构协处理器“提交命令 -> 等待中断 -> RTOS 唤醒 -> Runtime 返回”的闭环，而不只是启动一个裸机 demo。

### 5.4 Cache 接口说明的硬件一致性问题

`ethosu_flush_dcache` 在 NPU 读 CPU 写入的数据前做 clean；`ethosu_invalidate_dcache` 在 CPU 读取 NPU 写回的数据前做 invalidate/clean-invalidate。代码同时保留 range-based 与 whole-cache fallback，说明作者意识到 cache line 对齐、地址范围、大小溢出和保守回退。

工程推断：这类经验可迁移到 Linux DMA buffer、V4L2、RKNN/TensorRT/Jetson 的 buffer coherency 排查，但当前项目没有直接证明 Linux DMA-BUF/V4L2 实战。

## 6. 构建与链接问题分析

### 6.1 静态注册 TU 为什么可能被丢弃

仓库事实：`docs/12_first_inference_journey.md:127` 明确记录，`libquantized_ops_lib.a` / `libportable_kernels.a` 中没有外部强符号时，链接器可能不拉取 archive member，导致 `load_method` 前缺少 quantized/prim ops 注册。E84 SConscript 因此把以下文件直接列入 `src`：

- `executorch/kernels/prim_ops/register_prim_ops.cpp`
- `tinycnn/build/runner/executorch/kernels/quantized/quantized_ops_lib/RegisterCodegenUnboxedKernels_0.cpp`

证据：`applications/rt_ai_tinycnn_executorch/SConscript:94-120`。

工程推断：这证明候选人理解静态库 archive 提取规则、静态注册模式和 embedded toolchain 链接差异。

### 6.2 静态库顺序为什么导致 Undefined Reference

仓库事实：文档记录旧顺序中 util 库位于 quantized 库之前，导致 `get_init_index / check_dim_list_is_valid / get_out_numel` 相关 undefined reference；当前 SConscript 中顺序为：

```text
executorch
executorch_core
executorch_delegate_ethos_u
portable_kernels
quantized_kernels
quantized_ops_lib
kernels_util_all_deps
ethosu_core_driver
```

证据：`applications/rt_ai_tinycnn_executorch/SConscript:144-153`；`docs/12_first_inference_journey.md:128`。

### 6.3 `.got/.got.plt` 与 C++ vtable/全局指针异常

仓库事实：`docs/12_first_inference_journey.md:129` 记录 `.got/.got.plt` 未进入 `.data` 会导致启动复制表不拷贝，进而 C++ vtable/全局指针异常；`link.ld` 当前在 `.data` 中包含：

```text
*(.got .got.* .igot.plt .got.plt)
```

证据：`board/linker_scripts/link.ld:341-393`。

工程推断：这是项目最有区分度的部分之一，因为它跨 C++ ABI、linker script、startup copy table、MCU memory map 和实际 BusFault 诊断。

### 6.4 VMA、LMA、copy table、`.data`、DTCM、SRAM 的关系

仓库事实：`link.ld` 定义 `m55_data_INTERNAL`、`m55_nvm`、`m55_hyperram`、`m55_data_secondary` 等 memory regions；`.copy.table` 记录 `LOADADDR(.data)`、`ADDR(.data)`、`SIZEOF(.data)/4`；`.data` 运行在 `m55_data_INTERNAL`，load address 在 `m55_nvm_sel`。

证据：

- `board/linker_scripts/link.ld:53-66`
- `board/linker_scripts/link.ld:239-288`
- `board/linker_scripts/link.ld:341-393`

解释：VMA 是运行地址，LMA 是镜像加载地址。启动时 copy table 把 NVM 中初始化数据拷到 DTCM/SRAM 的运行地址。如果 `.got` 不在 `.data` 或不被 copy table 覆盖，C++ 运行期依赖的全局偏移表可能保持未初始化状态。

### 6.5 构建产物证据

- `Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision/tinycnn_scons_build.log` 记录 `LINK rt-thread.elf` 与 `scons: done building targets.`
- `Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision/rt-thread.elf` 存在，大小 `4329024`。
- `Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision/Debug/rtthread.hex` 存在，大小 `1757255`。

工程推断：这支撑“固件可构建且可用于板端验证”，但不等于“生产级 release 构建系统完善”。

## 7. 真板验证与自动对账

### 7.1 已完成的验证层级

| 层级 | 结果 | 证据 |
| --- | --- | --- |
| 模型结构/固定输入 | PASS | `tinycnn/model.py`；`docs/01_tinycnn_model.md` |
| PT2E INT8 固定输入一致性 | PASS | `tinycnn/reports/quantization_report.md` |
| Ethos-U delegation | PASS | `tinycnn/reports/delegation_report.md` |
| Vela/FVP 变体 | PASS | `tinycnn/reports/vela_optimization_report.md`；`optimization_results.csv` |
| PTE artifact 长度/Header/FNV | PASS | `docs/12_first_inference_journey.md:83-101`；`rt_ai_executorch_backend.c:458-520` |
| E84 Runtime init/load/bind | PASS | `docs/12_first_inference_journey.md:27-37` |
| E84 `Method::execute()` 返回 | PASS | `docs/12_first_inference_journey.md:37-40` |
| E84 output float bits | PASS | `docs/12_first_inference_journey.md:43-50` |
| FVP output | PASS | `tinycnn/reports/fvp_e84_final_compare.log` |
| E84/FVP Top-1 与 `1e-6` 数值一致 | PASS | `tinycnn/reports/e84_fvp_final_validation.md`；`scripts/validate_e84_fvp_output.py` |

### 7.2 Top-1 一致、`1e-6` 一致、Float Bit-Exact 的区别

- Top-1 一致：只说明 argmax 类别相同，不能说明数值完全一致。
- `1e-6` 数值一致：说明四个 float 的数值误差在阈值内，可信度高于只看 Top-1。
- Float Bit-Exact：要求二进制 float bits 完全一致。当前 E84 有 float bits，FVP 只有六位小数文本，因此不能声明 bit-exact。

### 7.3 为什么 `37 ms` 只能描述为端到端耗时

仓库事实：E84 日志只有：

```text
pre-call tick=9095
post-call tick=9132 status=0
```

这段覆盖 `Method::execute()` 调用和返回之间的所有内容，包括 ExecuTorch dispatch、Ethos-U Backend、core driver、NPU、IRQ、semaphore 和返回路径。没有拆分出纯 NPU counter 或硬件 PMU，所以不能写“Ethos-U55 纯 NPU 延迟 37 ms”。

### 7.4 单一全 1 输入的验证边界

E84 Runtime 代码调用 `rt_ai_executorch_runtime_fill_input_ones()`，当前真板日志显示 `input0 filled with ones scalar_type=6 bytes=110592`。这说明验证输入是固定的全 1 FP32 Tensor，不是摄像头图像流，也不是数据集采样。

### 7.5 自动对账脚本提升了可信度

`validate_e84_fvp_output.py` 解析 FVP 的四个 float 文本、E84 的四个 `float_bits`，解码 IEEE-754 float32，计算 Top-1、绝对误差，并检查 PTE loaded、NPU delegation、Program complete。测试文件覆盖 pass、误差超阈值、Top-1 mismatch、缺少输出、缺少 Program complete、非法 float_bits 和非法 tolerance。

证据：

- `scripts/validate_e84_fvp_output.py:13-173`
- `tests/test_validate_e84_fvp_output.py`
## 8. 与后续求职方向的匹配矩阵

| 方向 | 匹配度 | 项目能够证明 | 项目不能证明 | 简历应强调 | 简历位置 | 面试可能追问 | 后续补强 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 工业视觉算法工程师，偏 C++ 工程化和端侧部署 | 较高 | 模型编译、C++ Runtime、板端部署、内存/链接/验证闭环 | 真实工业数据、检测/分割精度、相机到 TinyCNN 的真实链路 | “视觉 TinyCNN 的端侧部署验证与数值对账”，不要写算法精度 | 项目经历靠前，放在偏部署版本 | 为什么不是只导出 ONNX？37 ms 是否纯 NPU？如何接真实摄像头？ | 做一个真实小型分类/检测模型，接摄像头预处理和输出 |
| 机器人感知算法工程师 | 中等 | 端侧推理部署、异构 NPU 调试、Runtime 生命周期 | SLAM、3D 视觉、点云、ROS 2、传感器融合 | 强调部署基础，不强调机器人算法 | 作为系统部署项目，排在机器人/视觉算法项目之后 | 如何从 2D TinyCNN 迁移到机器人感知？ | 补 ROS 2 + RGB-D/点云 + 小型检测/位姿估计项目 |
| 机器人视觉引导、定位、抓取与 6D 位姿 | 较低到中等 | 可证明将模型落到端侧硬件的能力 | 6D pose、PnP、点云配准、手眼标定、机械臂控制 | 只写“端侧推理部署经验”，不要写 6D/抓取 | 不宜作为主项目，可作为底层部署支撑 | 你做过姿态估计吗？怎么处理深度图？ | 补 6D pose 或 grasp pipeline，最好含相机标定与机械臂联调 |
| 端侧 AI 部署工程师 | 高 | PT2E/TOSA/Vela/PTE、FVP、E84 真板、artifact 校验、数值对账 | 多模型框架、生产级 OTA/监控、功耗/稳定性 | 编译链 + Runtime + 真板 PASS + 自动对账 | 项目经历第一或第二项 | PTE 是什么？FVP 与真板差异？如何保证 artifact 一致？ | 多输入模型、连续推理、内存峰值、错误恢复、功耗测试 |
| NPU Runtime、NN SDK、推理引擎工程师 | 高 | Delegate 注册、Program/Method/MemoryManager、planned buffer、Ethos-U core driver 回调 | 图优化器内部实现、算子 kernel 开发、大型 runtime 架构 | 突出 C++ Runtime 生命周期与 IRQ/semaphore 返回路径 | 项目经历靠前，技术栈写 ExecuTorch/Ethos-U | `Program::load` vs `load_method`？planned buffer 是什么？ | 读更多 ExecuTorch/TVM/TensorRT/RKNN runtime 源码，补算子或 profiler |
| 嵌入式 AI 软件工程师 | 高 | RT-Thread、Cortex-M55、Ethos-U55、cache、IRQ、linker、SCons、真板串口验证 | 长期稳定性、量产诊断、完整驱动发布流程 | 强调 BSP + Runtime + NPU 协同 | 项目经历第一项 | cache clean/invalidate 区别？`.got` 为什么进 `.data`？ | 多轮压力测试、watchdog、故障注入、内存统计 |
| Linux BSP、Camera、Buffer、V4L2 和多媒体系统软件 | 中等 | 对 cache/buffer/异构执行有迁移价值；M55 项目背景含 UVC/LCD DeepCraft | Linux kernel、V4L2、DMA-BUF、GStreamer、ISP | 不直接写 Linux BSP 经验，可写“理解 buffer coherency” | 放在嵌入式 AI 项目下，不作为 Linux BSP 主证据 | 你做过 V4L2 driver 吗？DMA-BUF 怎么同步？ | 补 RK3576/RK3588 Linux camera/V4L2 buffer 项目 |
| SoC SDK、NPU Driver、系统软件 | 较高 | PDL、NVIC、U55 power、core driver init、RTOS IPC、cache | 芯片级驱动 bring-up、kernel driver、firmware scheduler | 突出 Ethos-U55 平台适配和系统边界 | 与 Runtime 或嵌入式软件岗位同级强调 | `ethosu_init` 需要哪些平台资源？IRQ 丢失会怎样？ | 补 Linux NPU driver/SDK 调用栈、profiling 和错误恢复 |
| 自动驾驶感知部署和车端推理优化 | 中等 | 端侧部署、数值一致性、NPU/runtime 调试方法可迁移 | 车规平台、BEV/多传感器、TensorRT/DLA、量产性能 | 强调“部署验证方法论”，不要写自动驾驶经验 | 放在部署能力支撑项目，不作为主线 | 如何迁移到 TensorRT/Orin？怎么做精度回归？ | 补 TensorRT/Jetson 或 RKNN 真实视觉模型部署，加入 batch/profile/accuracy |

## 9. 项目在简历中的战略价值

### 9.1 与普通算法项目的差异

普通算法项目常见边界是训练 YOLO、导出 ONNX、调用 RKNN/TensorRT 或跑通现成 demo。本项目的差异在于：

- 不停在模型格式转换，而是进入 ExecuTorch EXIR、Ethos-U partition、TOSA/Vela、PTE。
- 不只看 PC 端输出，而是验证 embedded-PTE/QSPI FVP 和 E84 真板。
- 不只调用 API，而是移植 Runtime 生命周期和内存管理。
- 不只展示 Top-1，而是用 PTE hash、FVP/E84 同 PTE、float bits 和自动脚本做证据闭环。

工程推断：它更接近系统工程/部署工程，而不是算法指标项目。简历中应把它定位为“端侧 AI 部署与 Runtime 移植”，不是“TinyCNN 算法创新”。

### 9.2 与普通嵌入式项目的差异

普通 GPIO/UART/I2C/简单 RTOS 项目主要证明外设 API 和基本调度。本项目额外证明：

- C++ Runtime 与 C/RTOS ABI 桥接。
- NPU delegate 与 Ethos-U core driver 的异构执行。
- IRQ/semaphore 等待唤醒闭环。
- cache coherency 维护。
- PTE artifact、linker script、`.got`、copy table 和静态库顺序。
- FVP/真板数值对账。

工程推断：对嵌入式 AI、NPU Driver/Runtime、SoC SDK 岗位，比普通外设项目更有区分度。

### 9.3 与纯 Runtime 项目的差异

纯 Runtime 项目可能只关注接口和内存管理。本项目同时覆盖：模型侧、编译器侧、Runtime、BSP、Driver、RTOS、Linker、真板验证。

优势：故事完整，面试可讲点多，能展现跨层定位问题能力。

风险：容易被质疑每一层是否足够深。因此简历表达要聚焦三条主线，不要把所有名词堆在一起。

推荐主线：

1. 模型编译到 PTE：TinyCNN -> PT2E INT8 -> Ethos-U delegate -> TOSA/Vela -> FVP。
2. ExecuTorch Runtime 真板移植：Program/Method/MemoryManager/tensor binding/execute。
3. E84 平台闭环：IRQ/semaphore/cache/linker/GOT/artifact check/E84-FVP 对账。

### 9.4 最有价值的五个标签

| 排名 | 标签 | 为什么值钱 | 证据 |
| --- | --- | --- | --- |
| 1 | ExecuTorch Runtime 真板移植 | 区分于普通模型转换，直接进入 Runtime 生命周期 | `rt_ai_executorch_runtime.cpp`；`docs/12_first_inference_journey.md` |
| 2 | Ethos-U55 IRQ/RTOS 适配 | 体现 NPU driver/runtime 与 RTOS 协同 | `rt_ai_executorch_ethosu_psoc.c:112-418` |
| 3 | TOSA/Vela/PTE 编译链 | 体现端侧 AI 编译部署能力 | `export_ethosu.py`；`delegation_report.md`；`fvp_validation_report.md` |
| 4 | 嵌入式 C++ Linker/GOT 调试 | 稀缺且面试区分度高 | `link.ld:239-393`；`docs/12_first_inference_journey.md:123-132` |
| 5 | E84/FVP 数值一致性验证 | 比“跑通”可信度高，能说明验证意识 | `e84_fvp_final_validation.md`；`validate_e84_fvp_output.py` |

## 10. 简历表达

### 10.1 项目名称建议

| 名称 | 偏向 | 适合岗位 |
| --- | --- | --- |
| TinyCNN ExecuTorch Ethos-U55 端侧 AI 部署验证 | 端侧 AI | 端侧 AI 部署、嵌入式 AI 软件 |
| PSoC Edge E84 ExecuTorch Runtime 移植与 Ethos-U55 推理验证 | Runtime | NPU Runtime、NN SDK、推理引擎 |
| 视觉 TinyCNN 的 PTE 编译、板端执行与 FVP 数值对账 | 工业视觉部署 | 工业视觉算法部署、C++ 推理工程化 |
| RT-Thread + Cortex-M55/Ethos-U55 嵌入式 AI Runtime 集成 | 嵌入式系统 | 嵌入式软件、BSP、SoC SDK |
| PyTorch PT2E 到 TOSA/Vela/PTE 的 MCU NPU 编译部署链 | 编译部署链 | 模型部署、AI compiler/runtime 相关岗位 |

推荐最终项目名：**PSoC Edge E84 ExecuTorch Runtime 移植与 Ethos-U55 端侧推理验证**。这个名字最准确地覆盖真板、Runtime 和 NPU，同时避免夸大为生产级系统。

### 10.2 一句话项目介绍

- 30 字以内：`完成 TinyCNN ExecuTorch 到 Ethos-U55 真板验证。`
- 50 字版本：`将固定 TinyCNN 经 PT2E/TOSA/Vela 编译为 PTE，并在 E84 Ethos-U55 上跑通 ExecuTorch Runtime。`
- 80 字版本：`基于 PyTorch/ExecuTorch 构建 TinyCNN PT2E INT8 到 TOSA/Vela/PTE 的编译链，移植 E84 RT-Thread Runtime，完成真板推理与 FVP 1e-6 数值对账。`

### 10.3 版本 A：端侧 AI / NPU Runtime

项目描述：

在 PSoC Edge E84 CM55 + Ethos-U55 上完成 TinyCNN ExecuTorch Runtime 移植验证，将固定随机权重 TinyCNN 编译为 Ethos-U55 delegated PTE，接入 RT-Thread BSP，打通 `Program::load -> load_method -> MemoryManager -> tensor binding -> Method::execute()` 生命周期，并与 Corstone-300 FVP 做输出数值对账。

主要工作：

- 构建 `torch.export -> PT2E INT8 -> Ethos-U partition -> TOSA/Vela -> PTE` 编译链，验证 1 个 delegated subgraph、Vela `7` 个 NPU operators、`0` 个 Vela CPU operators。
- 实现 RT-AK-style C ABI 与 C++ Runtime 桥接，管理 `BufferDataLoader`、`Program`、`MethodMeta`、planned buffers、`MemoryManager` 和输入输出 Tensor。
- 在 E84 BSP 侧接入 Ethos-U55 平台初始化、IRQ 38、RT-Thread semaphore、mutex 和 cache clean/invalidate。
- 解决静态注册 TU 丢弃、静态库顺序和 `.got/.got.plt` 未复制导致的 C++ runtime 异常。
- 保存真板串口 float bits，并用脚本与 FVP 输出做 Top-1 和 `1e-6` 数值一致性验证。

项目成果：

- E84 真板 `Method::execute()` 返回 `status=0`，串口显示 `[TinyCNN] inference PASS`。
- E84/FVP Top-1 均为 `1`，最大绝对误差 `4.993568659e-07`。
- 形成 PTE artifact 长度、ET12 header、FNV/SHA 校验和自动对账脚本。

技术栈：PyTorch、ExecuTorch、PT2E、TOSA、Vela、Ethos-U55、C++17、C、RT-Thread、SCons、Cortex-M55、PSoC Edge E84。

适合岗位：端侧 AI 部署、NPU Runtime、NN SDK、推理引擎、嵌入式 AI 软件。

### 10.4 版本 B：工业视觉 / 机器人感知部署

项目描述：

以轻量视觉 TinyCNN 为载体，完成从 PyTorch 模型、量化编译、Ethos-U55 PTE 到 E84 板端执行的部署验证，并通过 FVP/E84 数值对账确认固定输入输出一致性。项目重点是视觉模型端侧部署链路和 C++ Runtime 工程化，不声明真实工业视觉数据集准确率或 3D/6D 位姿能力。

主要工作：

- 设计固定 TinyCNN 视觉 benchmark，输入 `[1,3,96,96]`、输出 `[1,4]`，用于部署链验证。
- 使用 PT2E INT8、TOSA/Vela 和 Ethos-U delegate 生成 PTE，并验证 FVP embedded/QSPI 两种加载模式。
- 在 RT-Thread BSP 中完成 ExecuTorch Runtime 初始化、输入填充、输出读取和 Top-1 解析。
- 定位并处理板端运行中的 artifact、链接顺序、GOT、IRQ/semaphore 和 cache 问题。
- 用 E84 float bits 与 FVP float 输出做自动数值对账。

项目成果：

- 固定输入下 E84 与 FVP 输出在 `1e-6` 容差内一致。
- 建立了从模型 artifact 到板端 Runtime 的可讲、可复查证据链。

技术栈：PyTorch、ExecuTorch、Vela、Ethos-U55、C++、RT-Thread、PSoC Edge、FVP、Python 验证脚本。

适合岗位：工业视觉部署工程师、机器人感知部署工程师、端侧推理工程师。

### 10.5 版本 C：嵌入式系统软件 / BSP

项目描述：

在 RT-Thread/PSoC Edge E84 CM55 工程中集成 ExecuTorch + Ethos-U55 Runtime，围绕 Cortex-M55、静态库、Linker Script、GOT、IRQ、semaphore、cache 和内存布局解决推理链路落板问题，完成真实板端推理和 FVP 数值对账。

主要工作：

- 在 SCons 中接入 ExecuTorch、Ethos-U delegate、quantized/portable kernels 和 Ethos-U core driver 静态库。
- 直接编译 `register_prim_ops.cpp` 和 `RegisterCodegenUnboxedKernels_0.cpp`，避免静态注册对象被链接器丢弃。
- 调整 `link.ld`，将 `.got/.got.plt` 放入 `.data`，确保 startup copy table 初始化 C++ 全局指针相关数据。
- 实现 Ethos-U55 IRQ 38、RT-Thread semaphore/mutex、cache range/whole fallback、U55 power init/deinit。
- 通过串口日志确认 `Method::execute()` 返回、输出 float bits 和 inference PASS。

项目成果：

- `rt-thread.elf` 和 `Debug/rtthread.hex` 构建产物存在，板端日志显示推理 PASS。
- 关键 runtime/linker/driver 问题形成文档化证据链。

技术栈：C/C++17、RT-Thread、SCons、GNU Arm Toolchain、Cortex-M55、Ethos-U55、Linker Script、NVIC、CMSIS cache API。

适合岗位：嵌入式 AI 软件、BSP、SoC SDK、NPU Driver/Runtime。

### 10.6 一页简历 4 条精简版

- 构建 TinyCNN `torch.export -> PT2E INT8 -> TOSA/Vela -> ExecuTorch PTE` 编译链，验证 1 个 Ethos-U delegated subgraph、Vela `7` 个 NPU operators、`0` 个 Vela CPU operators。
- 在 PSoC Edge E84 RT-Thread BSP 中移植 ExecuTorch Runtime，打通 `Program::load`、`load_method`、planned buffers、`MemoryManager`、Tensor 绑定和 `Method::execute()`。
- 实现 Ethos-U55 平台适配，接入 IRQ 38、RT-Thread semaphore/mutex、cache clean/invalidate、U55 上电与 deinit，解决推理返回路径。
- 通过 PTE 长度/Header/FNV/SHA 校验、E84 串口 float bits 和 FVP 输出对账，固定输入下 Top-1 一致、最大误差 `4.99e-7`。

### 10.7 技能关键词

| 类别 | 关键词 |
| --- | --- |
| 模型与编译 | PyTorch、torch.export、PT2E、INT8 Quantization、ExecuTorch EXIR、Ethos-U Partitioner、TOSA、Vela、PTE |
| Runtime | ExecuTorch Runtime、Delegate、Program::load、MethodMeta、load_method、MemoryAllocator、HierarchicalAllocator、MemoryManager、Tensor binding |
| 嵌入式系统 | RT-Thread、MSH、SCons、C/C++17、C ABI、Cortex-M55、startup copy table、static allocation |
| 构建与链接 | GNU Arm Toolchain、static archive、library order、register translation unit、`.got/.got.plt`、VMA/LMA、Linker Script |
| 硬件与平台 | PSoC Edge E84、Ethos-U55、NVIC、IRQ 38、U55 base address、PDL、D-cache、HyperRAM/NVM/DTCM/SRAM |
| 验证与调试 | FVP、serial log、PTE header/hash、FNV-1a32、SHA256、float bits、Top-1、max abs error、pytest、artifact validation |
## 11. 高价值面试问题

| 问题 | 面试官为什么会问 | 项目证据 | 回答要点 | 容易答错 |
| --- | --- | --- | --- | --- |
| 1. PT2E、TOSA、Vela 的关系是什么？ | 判断是否理解编译链分层 | `export_ethosu.py`；`docs/02_executorch_pt2e_pipeline.md` | PT2E 做量化图转换，Ethos-U partition 后 lower 到 TOSA，Vela 把 TOSA 编译为 Ethos-U command stream/PTE 相关产物 | 把 TOSA、Vela、PTE 说成同一种格式 |
| 2. Delegate 是什么？ | 判断 Runtime/accelerator 分工 | `delegation_report.md`；`runtime.cpp:559-564` | Delegate 把可支持子图交给后端执行；本项目 Ethos-U delegated subgraph 为 1，Vela 内 NPU ops 为 7 | 说成“整个程序都在 NPU 上跑” |
| 3. PTE 是什么？ | 判断是否理解 ExecuTorch artifact | `docs/12_first_inference_journey.md:13`；`e84_fvp_final_validation.md` | PTE 是 ExecuTorch Program 字节流，含 ET12 header 和段数据；Runtime 用 `Program::load` 加载 | 把 PTE 说成 TFLite 或普通权重文件 |
| 4. `Program::load` 和 `load_method` 区别？ | 判断 Runtime 生命周期理解 | `runtime.cpp:568-575`、`:652-660` | `Program::load` 解析 PTE 为 Program；`load_method` 在 MemoryManager 支持下加载具体 method，如 `forward` | 说成两个都是“加载模型”没有差别 |
| 5. `MemoryManager` 的作用？ | 判断 embedded runtime 内存意识 | `runtime.cpp:601-650` | 汇总 method allocator、planned memory、temp allocator，支撑 method load 和 execute 临时内存 | 忽略 planned buffer，只说 malloc |
| 6. Planned Buffer 是什么？ | 判断是否读过 MethodMeta | `runtime.cpp:606-646`；FVP log `planned buffer 0` | 编译期规划的 method 内存区，由 `MethodMeta` 给出数量和大小，Runtime 分配后交给 `HierarchicalAllocator` | 说成输入输出 buffer |
| 7. 输入输出地址为什么可能相同？ | 判断是否能解释 arena 复用 | `docs/12_first_inference_journey.md:32-33`、`:58` | `input0` 与 `output0` 都在 arena 中，ExecuTorch 内存规划可复用，同地址不代表 size 相同或数据没更新 | 误判为内存覆盖 bug |
| 8. 静态注册为什么会被链接器丢掉？ | 判断 C++/linker 基础 | `docs/12_first_inference_journey.md:127`；SConscript | archive member 没有被强符号引用时不会被拉入，静态注册副作用可能丢失 | 以为链接 `.a` 就一定包含所有对象 |
| 9. 静态库顺序为什么重要？ | 判断 GNU ld 规则 | `docs/12_first_inference_journey.md:128`；SConscript | ld 通常从左到右解析，依赖库应在使用者后面；本项目把 `kernels_util_all_deps` 放到量化库后 | 认为库顺序无关 |
| 10. `.got` 是什么？ | 判断 C++ ABI/嵌入式启动理解 | `link.ld:385-388`；`docs/12_first_inference_journey.md:17` | Global Offset Table，C++ 全局指针/虚表相关访问可能依赖它；需被初始化复制到运行地址 | 只说是 Linux 动态链接概念，忽略 bare-metal/embedded 也可能出现 |
| 11. VMA 与 LMA 区别？ | 判断 linker script 能力 | `link.ld:239-288`、`:341-393` | VMA 是运行地址，LMA 是加载地址；启动 copy table 将 NVM 数据搬到 DTCM/SRAM | 把二者混为一个地址 |
| 12. IRQ 与 Semaphore 如何唤醒推理线程？ | 判断 NPU/RTOS 协同 | `rt_ai_executorch_ethosu_psoc.c:148-190`、`:340-379` | core driver 等待 semaphore；NPU IRQ 进入 handler，调用 `ethosu_irq_handler`，释放等待路径使 `execute` 返回 | 只说“中断来了就好了”，不解释等待对象 |
| 13. Cache Clean 和 Invalidate 区别？ | 判断硬件一致性 | `rt_ai_executorch_ethosu_psoc.c:195-337` | clean 把 CPU cache 写回供 NPU 读；invalidate/clean-invalidate 让 CPU 重新读 NPU 写回结果 | 把 clean 和 invalidate 反过来 |
| 14. FVP 与真板验证的区别？ | 判断验证边界 | `docs/04_fvp_runner_validation.md`；`e84_first_inference_serial.log` | FVP 验 PTE/runner/模拟 Ethos-U；真板验证 PSoC Edge 电源、IRQ、cache、RTOS、linker 等 | 把 FVP PMU 当 E84 板端时间 |
| 15. 数值一致和 Bit-Exact 的区别？ | 判断是否诚实表达结果 | `e84_fvp_final_validation.md` | 当前只证明 `1e-6` 数值一致；FVP 未打印完整 float bits，不能证明 bit-exact | 把 Top-1 一致或误差小写成 bit-exact |
| 16. 37 ms 为什么不是纯 NPU 时间？ | 判断性能表述严谨性 | `docs/12_first_inference_journey.md:55` | tick 包住整个 `Method::execute()`，包含 Runtime、driver、IRQ、等待和返回 | 写成 “NPU latency 37 ms” |
| 17. 当前 Runtime 的通用性边界？ | 判断是否会夸大 | `backend.c` constants；`runtime.cpp` IO/planned limits | 当前面向 TinyCNN embedded PTE、一输入一输出、固定 artifact 校验；不是生产通用后端 | 声称任意模型都支持 |
| 18. 如何扩展到真实视觉模型？ | 判断后续工程路线 | 当前缺口清单 | 先换真实小模型，建立数据集/accuracy，接摄像头预处理，增加连续推理和错误路径 | 直接说“换模型即可”，忽略算子、内存、输入预处理 |
| 19. 如何迁移到 RK3588、Jetson、BM1688？ | 判断迁移抽象能力 | Runtime/平台分层 | 可迁移的是 artifact 校验、runtime 生命周期、buffer coherency、数值回归；具体 SDK/API/driver 都要重做 | 把 Ethos-U PTE 说成能直接跑 RKNN/TensorRT |
| 20. 如何做生产级稳定性验证？ | 判断工程成熟度 | 当前报告明确未验证 | 连续推理、超时恢复、错误 PTE、内存峰值、功耗/温度、watchdog、日志压测、版本化 artifact | 把单次 PASS 说成稳定可靠 |

### 11.1 可直接作答版本

#### 1. PT2E、TOSA、Vela 的关系是什么？

参考回答：

这个项目里我把它分成三层理解。PT2E 是 PyTorch/ExecuTorch 侧的量化导出流程，先用 `torch.export` 得到可导出的图，再通过 `prepare_pt2e` 插 observer，使用固定样本校准，最后 `convert_pt2e` 得到 INT8 图。Ethos-U partitioner 会把能交给 Ethos-U 的子图切出来，lower 到 TOSA。TOSA 是中间表示，Vela 是 Arm Ethos-U 的编译器，它把 TOSA 网络编译成适合 Ethos-U55 执行的 command stream 和相关元数据，最后被打包进 ExecuTorch PTE。

在本项目里，证据不是只有流程图：`export_ethosu.py` 里能看到 `torch.export`、`prepare_pt2e`、`convert_pt2e`、`EthosUPartitioner`、`to_edge_transform_and_lower` 和 `save_pte_program`；报告里记录了 1 个 delegated subgraph、Vela `NPU operators = 7`、`CPU operators = 0`。

边界：不能把 PT2E、TOSA、Vela、PTE 混成同一种东西；也不能说生成 TOSA/Vela 产物就等于板端部署完成。

#### 2. Delegate 是什么？

参考回答：

Delegate 可以理解为 Runtime 把一部分可支持的计算图交给特定后端执行的机制。ExecuTorch 本身负责 Program/Method 的生命周期、输入输出和调度；Ethos-U delegate 负责把被 partition 的子图交给 Ethos-U Backend，再由 Vela 生成的命令流和 Ethos-U core driver 在 NPU 上执行。

本项目里有两层数字要分开：ExecuTorch delegation report 里是 1 个 delegated subgraph、29 个 delegated EXIR nodes；Vela 编译后看到的是 7 个 NPU operators、0 个 Vela CPU operators。前者是图分区视角，后者是 Vela lowering 和融合后的 NPU 执行视角。

边界：`CPU operators = 0` 只说明 Vela delegated network 内没有 Vela CPU fallback，不代表整个应用流程没有 CPU 工作，也不代表输入预处理、Runtime dispatch 和输出处理都在 NPU 上。

#### 3. PTE 是什么？

参考回答：

PTE 是 ExecuTorch Program 的二进制字节流，可以理解为 ExecuTorch Runtime 要加载的模型程序 artifact。它不是 `.tflite`，也不是单纯权重文件。Runtime 通过 `BufferDataLoader` 指向 PTE 字节，再调用 `Program::load` 解析出 Program，然后加载具体 method，比如这个项目里的 `forward`。

在这个项目里，PTE 的工程证据包括：大小 `31696 bytes`、Header 中有 `ET12`、板端 FNV-1a32 是 `0xdc0bdb6e`、PC 侧 SHA256 是 `5523dd...50b654c2`。E84 板端 `tinycnn_artifact_check` 会先检查长度、Header、16 字节对齐和 FNV，避免把错误资源、截断数组或错误 flash 区当成模型跑。

边界：PTE 生成成功只是 artifact 生成成功；还需要嵌入 BSP、链接、加载、分配内存、执行 delegate、处理 IRQ/cache 并拿到输出，才算端侧部署验证。

#### 4. `Program::load` 和 `load_method` 的区别？

参考回答：

`Program::load` 是把 PTE 字节流解析成 ExecuTorch 的 Program 对象，相当于先让 Runtime 认识这个模型程序里有哪些 method。`load_method` 是在已有 Program 里加载某一个 method，比如 `forward`，并且这一步需要 `MemoryManager` 支持，因为 method 加载会涉及 planned buffer、method allocator、temp allocator 等运行时内存。

在本项目代码里，`rt_ai_executorch_runtime.cpp` 先构造 `BufferDataLoader`，再 `Program::load(g_ctx.loader.ptr())`；之后调用 `get_method_name(0)` 得到 `forward`，再通过 `method_meta` 读取 planned buffer 信息，建立 `MemoryManager`，最后才 `load_method(g_ctx.method_name, g_ctx.memory_manager.ptr())`。

边界：不要把这两个都笼统说成“加载模型”。`Program::load` 是加载 Program，`load_method` 是在内存管理器准备好后加载具体可执行 method。

#### 5. `MemoryManager` 的作用？

参考回答：

在 ExecuTorch 这种嵌入式 Runtime 里，不能假设有无限动态内存。`MemoryManager` 的作用是把 method allocator、planned memory 和 temp allocator 组合起来，给 method 加载和执行提供明确的内存来源。

本项目里我用了两个静态 pool：method pool 和 temp pool，当前配置都是 512 KiB。Runtime 先从 `MethodMeta` 读取 planned buffer 数量和大小，对每个 planned buffer 做 16 字节对齐分配，然后构造 `HierarchicalAllocator`，再把 method allocator、planned memory 和 temp allocator 传给 `MemoryManager`。只有这部分完成后，`load_method` 才有足够上下文加载 `forward`。

边界：不能简单说 `MemoryManager` 就是 malloc。更准确地说，它把编译期规划内存、method 生命周期内存和临时执行内存组织成 Runtime 可控的内存模型。

#### 6. Planned Buffer 是什么？

参考回答：

Planned Buffer 是 ExecuTorch 在 method meta 里记录的、执行该 method 需要的规划内存区。它不是输入 Tensor，也不是输出 Tensor，而是模型执行过程中需要由 Runtime 提前提供的内部内存。Runtime 需要先查询 `num_memory_planned_buffers()`，再逐个查询 `memory_planned_buffer_size(id)`，按要求分配并交给 `HierarchicalAllocator`。

在本项目 E84 真板日志里，`init complete planned_buffers=1 method_pool=524288 temp_pool=524288`，FVP 日志里也能看到 planned buffer 相关信息。这说明 method 的 planned memory 被正确识别和分配，`load_method` 才能继续往下走。

边界：Planned Buffer 不等同于输入输出 buffer。输入输出地址可能来自同一个 arena 规划，但 planned buffer 是 method 内部执行需要的内存计划。

#### 7. 输入输出地址为什么可能相同？

参考回答：

这个项目的真板日志里，`input0=0x64480000 bytes=110592`，`output0=0x64480000 bytes=16`，看起来输入和输出地址相同。这里不能直接判断为 bug，因为 ExecuTorch 的内存规划可能在 arena 内复用同一段地址。输入执行前占用大 buffer，执行结束后输出只需要 16 字节，同一个起始地址在不同生命周期阶段被复用是合理的。

关键证据是：`Method::execute()` 返回 `status=0`，`get_outputs` 后输出 Tensor 有 4 个 float，E84 打出了四个 `float_bits`，并且和 FVP 输出在 `1e-6` 内一致。这些证据共同说明不是简单的输出没写出来。

边界：同地址不必然是 bug，但也不能只凭同地址说一定正确。必须结合生命周期、Tensor size、execute 返回和数值对账判断。

#### 8. 静态注册为什么会被链接器丢掉？

参考回答：

很多 C++ Runtime 或 kernel 库会依赖静态注册：某个 translation unit 里的全局对象或注册函数在程序启动或链接时产生副作用，把 operator 注册到表里。但如果这些 translation unit 被打进 `.a` 静态库，而没有强符号被外部引用，GNU ld 可能不会把对应 archive member 拉进最终 ELF。结果就是源码在库里，但注册副作用没有进入固件，`load_method` 时可能找不到 operator。

本项目里专门处理了两个注册 TU：`executorch/kernels/prim_ops/register_prim_ops.cpp` 和 `RegisterCodegenUnboxedKernels_0.cpp`。E84 SConscript 不是只链接 `.a`，而是把这两个 `.cpp` 直接列进 `src` 编译进 ELF，避免被 archive 提取规则丢掉。

边界：不能认为“链接了这个 `.a`，所有对象就一定进 ELF”。静态库只会按未解析符号需求拉取成员，纯副作用式注册特别容易踩坑。

#### 9. 静态库顺序为什么重要？

参考回答：

在传统 GNU ld 模型里，静态库解析通常是从左到右扫描。一个库如果依赖另一个库，提供依赖符号的库通常要放在使用者后面。否则链接器扫描到依赖库时还没看到未解析引用，后面再看到引用时不会自动回头重新扫描前面的库。

本项目里曾经遇到 util 库顺序问题，导致 `get_init_index`、`check_dim_list_is_valid`、`get_out_numel` 之类符号 undefined reference。当前 SConscript 的顺序把 `kernels_util_all_deps` 放在 `quantized_kernels` 和 `quantized_ops_lib` 之后，避免这个问题。

边界：不要把链接顺序问题归因成头文件或 include path 问题。include 解决编译期声明，静态库顺序解决链接期符号解析。

#### 10. `.got` 是什么？

参考回答：

`.got` 是 Global Offset Table，全局偏移表。它常见于位置无关或全局对象访问相关场景，但在嵌入式 C++ 静态链接里也可能出现。C++ 的虚函数、全局对象、函数指针或某些重定位访问可能依赖 GOT 条目。如果 `.got/.got.plt` 没有被放进会初始化的运行时数据段，上电后这些条目可能保持未初始化状态，表现为 vtable 或全局指针异常。

本项目里 `link.ld` 把 `*(.got .got.* .igot.plt .got.plt)` 放进 `.data`，而 `.copy.table` 里有 `LOADADDR(.data)`、`ADDR(.data)`、`SIZEOF(.data)/4`。这样启动时会把 NVM 中的初始化数据复制到 DTCM 的 `.data` 运行地址，保证 C++ Runtime 依赖的 GOT 条目有效。

边界：不要只把 GOT 当成 Linux 动态链接知识。这个项目里的关键点是 bare-metal/RTOS 启动复制表是否覆盖到了 GOT。

#### 11. VMA 与 LMA 是什么？

参考回答：

VMA 是程序运行时使用的地址，LMA 是镜像中初始化数据的加载地址。在 MCU 上，初始化数据常常存放在 flash/NVM，运行时要搬到 RAM/DTCM/SRAM。启动代码会根据 copy table，把 `LOADADDR(.data)` 指向的镜像内容复制到 `ADDR(.data)` 对应的运行地址。

在 E84 的 `link.ld` 里，`.data` 运行在 `m55_data_INTERNAL`，加载地址在 `m55_nvm_sel`。copy table 记录 `.data`、SOC memory、UVC stream buffer、ML model data、ITCM code 等复制项。`.got/.got.plt` 被放进 `.data` 后，也会跟随 `.data` 被复制到运行地址。

边界：不能把 VMA/LMA 简化成“一个段一个地址”。在嵌入式系统里，运行地址和加载地址常常不同，启动复制是否正确直接影响 C++ 全局对象、vtable 和模型资源。

#### 12. IRQ 与 Semaphore 如何唤醒推理线程？

参考回答：

Ethos-U 执行不是 CPU 函数同步算完这么简单。Runtime/Backend 把 command stream 提交给 Ethos-U core driver，core driver 启动 NPU 后需要等待硬件完成。这个等待在 RTOS 上应该映射成 semaphore 等待，而不是裸机死循环。

本项目的 PSoC 平台层实现了 `ethosu_semaphore_create/take/give`，底层调用 RT-Thread 的 `rt_sem_create`、`rt_sem_take`、`rt_sem_release`。同时通过 `Cy_SysInt_Init` 注册 U55 IRQ handler，`NVIC_EnableIRQ` 使能中断；IRQ 到来后调用 `ethosu_irq_handler(&g_executorch_ethosu_driver)`，驱动内部释放等待路径，最终让 `Method::execute()` 返回。

边界：不要只说“中断触发后继续执行”。要讲清楚等待对象是 semaphore，IRQ handler 要接到 Ethos-U core driver，主线程从 `Method::execute()` 返回才说明闭环成立。

#### 13. Cache Clean 和 Invalidate 的区别？

参考回答：

Clean 是把 CPU D-cache 里的脏数据写回到内存，适合 NPU 读取 CPU 刚写好的输入或 command buffer 前使用。Invalidate 是让 CPU cache 中对应行失效，适合 NPU 写完输出后，CPU 再从内存读取最新结果。很多实际平台会根据方向做 clean、invalidate 或 clean-invalidate。

本项目的 `rt_ai_executorch_ethosu_psoc.c` 实现了 `ethosu_flush_dcache` 和 `ethosu_invalidate_dcache`。配置打开 `RT_AI_EXECUTORCH_ETHOSU_CACHE_RANGE=1` 时，会按 base address 和 size 做 cache line 对齐后的 range 操作；如果 range 参数不合法或关闭 range 模式，则回退到 whole-cache clean/clean-invalidate。

边界：不要把 clean/invalidate 说反。NPU 读 CPU 写的数据前重点是 clean；CPU 读 NPU 写的数据前重点是 invalidate 或 clean-invalidate。

#### 14. FVP 与真板验证的区别？

参考回答：

FVP 是 Arm 的虚拟平台，它可以验证 PTE、runner、Ethos-U delegate 路径和输出是否能在 Corstone-300 Ethos-U55 模拟环境里跑通。真板验证则验证 PSoC Edge E84 上真实 BSP、U55 base address、IRQ、电源、cache、linker、RT-Thread IPC 和串口输出是否成立。

本项目里 FVP 日志证明同一 PTE 能被 runner 加载，`NPU delegations: 1`，并打印四个 float 输出；E84 日志证明 `Ethos-U platform init ok irq=38 base=0x44600000`、`Method::execute()` 返回、输出 float bits 和 `[TinyCNN] inference PASS`。最后用脚本把两边输出做 Top-1 和 `1e-6` 数值对账。

边界：不能把 FVP PMU 或 FVP cycle 当成 E84 板端真实性能，也不能用 FVP PASS 替代真板 IRQ/cache/linker 验证。

#### 15. 数值一致和 Bit-Exact 的区别？

参考回答：

数值一致是指两个输出在某个容差内足够接近，比如本项目设置 `1e-6`，E84 解码后的 float 和 FVP 打印的 float 最大绝对误差是 `4.993568659e-07`。Bit-Exact 是更强要求，要求每一个 float 的二进制 bit 完全相同。

本项目不能声明 Float Bit-Exact，因为 E84 串口打印了完整 `float_bits`，但 FVP 日志只打印六位小数文本，没有打印 FVP 侧完整 bits。我们只能把 FVP 文本 float 与 E84 bits 解码出来的 float 做容差比较。

边界：Top-1 一致最弱，只说明类别 argmax 一样；`1e-6` 数值一致更强；Bit-Exact 最强。当前项目停在 `1e-6` 数值一致，不到 Bit-Exact。

#### 16. 37 ms 为什么不是纯 NPU 时间？

参考回答：

E84 日志里的 37 ms 来自 `pre-call tick=9095` 到 `post-call tick=9132`，包住的是整个 `Method::execute()` 调用。这个区间里包含 ExecuTorch Runtime dispatch、Ethos-U Backend、core driver、NPU 执行、IRQ 38、RT-Thread semaphore 等待/唤醒和返回后的状态处理。

所以正确表述是：E84 上 `Method::execute()` 端到端返回耗时约 37 ms，证明执行链没有卡死并完整返回。它不是纯 Ethos-U55 NPU kernel latency。如果要测纯 NPU，需要硬件计数器或 driver/profiler 层拆分，比如单独统计 NPU active cycles、CPU wait cycles 和 Runtime overhead。

边界：简历和面试都不要写“Ethos-U55 纯 NPU 延迟 37 ms”。这会被懂 Runtime 的面试官抓住。

#### 17. 当前项目的通用性边界在哪里？

参考回答：

当前项目是 TinyCNN/E84 BSP-specific 的 ExecuTorch Runtime 路径，不是通用生产后端。它默认 embedded PTE，artifact check 里写了 TinyCNN 的 PTE size 和 FNV，当前真板验证是一输入一输出、单个 method `forward`、固定全 1 输入、固定随机权重模型。配置里也有 planned buffer 和 IO tensor 数量上限。

它已经证明了把一个固定 TinyCNN PTE 跑通 E84 Ethos-U55 的完整技术路径，但还没有证明任意模型、多输入输出、动态 shape、多模型切换、错误恢复、生产级稳定性或通用 RT-AK Backend。

边界：可以说“BSP-specific runtime path completed”，不能说“完成通用生产级 RT-AK ExecuTorch Backend”。

#### 18. 如何扩展到真实视觉模型？

参考回答：

我会分四步做。第一步换成真实小模型，比如小型分类或检测网络，并建立真实数据集和 PC baseline，明确 accuracy/mAP 等指标。第二步重新走导出链，确认 PT2E、TOSA/Vela、PTE 和 FVP 都能通过，检查是否有不支持算子或内存超限。第三步接入真实输入链路，比如 UVC 摄像头 YUYV/RGB 转换、resize、normalize，把预处理结果写入 ExecuTorch input tensor。第四步做板端连续推理、输出显示、错误路径和 PC/FVP/板端数值回归。

这个项目已经提供 Runtime、PTE 校验、IRQ/cache、linker 和自动对账方法，但真实视觉模型还需要数据、指标、预处理和任务输出闭环。

边界：不能说“换模型文件就行”。真实模型可能带来不支持算子、activation 内存上升、输入预处理耗时、量化精度下降和输出后处理复杂度。

#### 19. 如何迁移到 RK3588、Jetson、BM1688？

参考回答：

不能直接迁移 PTE，因为 Ethos-U PTE 是 ExecuTorch/Ethos-U 链路的 artifact，RK3588、Jetson、BM1688 分别有自己的模型格式、SDK 和 Runtime。能迁移的是方法论：artifact 版本和 hash 校验、Runtime 生命周期拆解、输入输出 buffer 管理、cache/DMA 一致性意识、板端日志、PC/板端数值回归和性能拆分。

如果迁移到 RK3588，我会重点看 ONNX/RKNN 转换、RKNN Toolkit、RGA/V4L2/DMA-BUF 和 NPU profiler；Jetson 则看 ONNX/TensorRT engine、CUDA/DLA、profiling 和 precision 校验；BM1688 则看 TPU-MLIR/BMRuntime、设备内存和 bmodel 验证。每个平台都要重新建立真实模型 artifact 和板端验证链。

边界：不能说 Ethos-U 的 PTE 能直接跑到 RKNN/TensorRT/BMRuntime。跨平台迁移的是工程能力，不是 artifact 本身。

#### 20. 如何做生产级稳定性验证？

参考回答：

我会把当前“单次固定输入 PASS”扩展成多层验证。首先做连续推理，比如 1 千次、1 万次，记录 pass/fail、min/max/avg、top1 是否稳定、内存是否泄漏。其次做负向用例，包括错误 PTE、错误 header、错误 hash、错误输入尺寸、错误 scalar type、NPU IRQ 超时。第三做资源统计，记录 method/temp/planned buffer 使用量、峰值内存、栈和堆。第四做系统级稳定性，包括 watchdog、超时恢复、反复 init/deinit、掉电/重启、温度和功耗。第五做版本化 artifact 管理，用 SHA256、构建版本、模型版本和脚本自动对账保证可追溯。

当前项目已经有 artifact check、E84/FVP 自动对账和测试脚本，这是生产级验证的起点；但还没有长期压力、故障注入、功耗和恢复策略，所以不能称为生产级稳定。

边界：单次 `[TinyCNN] inference PASS` 只能证明路径跑通，不能证明量产稳定。
## 12. 项目缺口与下一步路线

### 12.1 当前缺口

| 缺口 | 是否已在仓库中体现 | 影响 |
| --- | --- | --- |
| 固定随机权重 TinyCNN | 已明确 | 不能证明真实业务模型能力 |
| 单一固定输入/全 1 输入 | 已明确 | 不能证明数据分布鲁棒性 |
| 没有真实摄像头输入进入 TinyCNN ExecuTorch 链路 | 已明确 | 对工业视觉闭环仍不足 |
| 没有真实数据集 | 已明确 | 不能写 accuracy/mAP/召回率 |
| 没有多模型 | 已明确 | 不能称通用 backend |
| 没有动态输入/动态 shape | 已明确 | 泛化能力未证明 |
| 没有长期稳定性测试 | 已明确 | 不能称生产级稳定 |
| 没有纯 NPU 时间测量 | 已明确 | 37 ms 只能写端到端 |
| 没有 Float Bit-Exact | 已明确 | 只能写 `1e-6` 数值一致 |
| 没有功耗数据 | 未见证据 | 不能支撑低功耗优化结论 |
| 没有系统化内存峰值分析 | 只有局部 pool/planned 数据 | 不能说内存已优化到生产级 |
| 仍依赖 WSL 预构建静态库 | README 已说明 | 复现闭环依赖外部构建环境 |
| 尚未形成通用生产级 RT-AK ExecuTorch Backend | README/docs 已说明 | 简历必须避免“通用后端发布” |

### 12.2 第一阶段：求职展示收尾

目标：让面试官 3 分钟内看懂项目价值。

建议：

- 在 README 顶部放一张“证据链表”：编译链、Runtime、平台适配、真板日志、FVP 对账、限制。
- 把 `docs/12_first_inference_journey.md` 和 `docs/13_e84_fvp_final_validation.md` 放在最显眼位置。
- 为串口日志、FVP 日志、对账脚本提供最小复现命令。
- 明确写：不证明真实数据集准确率、不证明 Float Bit-Exact、不证明生产级稳定。

### 12.3 第二阶段：工程化增强

建议补强：

- `tinycnn_run_loop` 的真实板端多次连续推理日志，并保存 pass/fail/min/max/avg。
- 错误 PTE、错误 header、错误 hash、错误尺寸的负向测试。
- Runtime init/deinit 重复调用测试。
- `Method::execute()` 超时或 IRQ 丢失时的错误恢复策略。
- method/temp/planned/input/output 内存统计日志。
- 关闭调试日志后的端到端耗时对比。

这些会把“首次跑通”提升到“工程可维护”。

### 12.4 第三阶段：真实视觉模型

建议补一个小而完整的真实视觉模型，不求复杂，但必须有真实输入和真实指标：

- 小型图像分类：例如 4 类工业小件/手势/缺陷样本，记录 train/val/test accuracy。
- 小型目标检测：例如低分辨率检测，记录 mAP 或 precision/recall。
- 摄像头输入：UVC/YUYV/RGB 预处理到模型输入 Tensor。
- 输出：串口/LCD 显示分类或框。
- 验证：PC baseline、FVP/板端输出、少量真实样本回归。

注意：这才是工业视觉简历的算法/数据闭环；当前 TinyCNN 项目只是部署链验证闭环。

### 12.5 第四阶段：向工业视觉和机器人感知迁移

当前已经具备的能力：

- 编译 artifact 生成与校验。
- Runtime 生命周期和内存管理。
- NPU/RTOS/IRQ/cache 协同。
- 板端日志与 PC/FVP 自动对账。
- 链接脚本和静态库问题定位。

未来可以迁移扩展的方向：

| 平台/方向 | 可以迁移的能力 | 需要新增的能力 |
| --- | --- | --- |
| Jetson | TensorRT engine 校验、buffer 生命周期、profile 与数值回归思路 | CUDA/TensorRT API、DLA/GPU profiling、真实模型 |
| RK3588/RKNN | 模型转换与板端验证方法论 | RKNN Toolkit、RGA/V4L2/DMA-BUF、NPU profiler |
| BM1688 | artifact/SDK/runtime 调试思路 | TPU-MLIR/BMRuntime、设备内存与 profiling |
| Linux | cache/buffer 一致性意识 | kernel/user DMA-BUF、V4L2、media pipeline |
| ROS 2 | 部署模块化思路 | node、topic、tf、实时性、传感器同步 |
| RGB-D/点云 | 数值验证和端侧 pipeline 意识 | 相机标定、深度配准、PCL/Open3D、点云网络 |
| 6D 位姿/机械臂抓取 | 端侧推理部署能力 | pose estimator、PnP/ICP、手眼标定、抓取规划和控制 |

## 13. 项目综合评级

| 维度 | 评分 | 理由 |
| --- | ---: | --- |
| 技术深度 | 8.5/10 | 覆盖 PT2E/TOSA/Vela、ExecuTorch Runtime、Ethos-U55、RTOS、linker 和真板验证；缺少算子内核或生产级 profiler 深挖 |
| 系统完整度 | 7.5/10 | 固定 TinyCNN 从模型到真板/FVP 对账闭环完整；真实摄像头、真实数据集、多模型和稳定性不完整 |
| C++ 工程能力 | 8/10 | 有 RuntimeSlot、placement new、allocator、C ABI、错误映射和静态库/linker 调试；缺少大型 C++ 模块化测试 |
| 嵌入式能力 | 8.5/10 | RT-Thread、IRQ、semaphore、cache、linker、Cortex-M55、固件构建都有真证据 |
| Runtime 能力 | 8.5/10 | Program/Method/MemoryManager/planned buffer/tensor binding/execute 链路完整；通用后端边界仍有限 |
| 模型部署能力 | 8/10 | PT2E/Vela/PTE/FVP/E84 都有证据；真实模型部署和多模型未证明 |
| 算法能力 | 4/10 | TinyCNN 是固定随机权重 benchmark，不证明算法训练、精度优化或真实业务建模 |
| 可复现性 | 7/10 | 有命令、日志、脚本、artifact hash；但 E84 BSP 仍依赖 WSL 预构建静态库 |
| 简历区分度 | 9/10 | Runtime + NPU + linker + 真板/FVP 对账比普通 demo 更稀缺 |
| 面试可讲性 | 9/10 | 可讲问题多且有真实坑：PTE、delegate、planned buffer、IRQ、cache、GOT、库顺序 |
| 对工业视觉岗位帮助 | 7/10 | 对部署工程强，对算法指标弱；需补真实视觉模型/数据 |
| 对机器人感知岗位帮助 | 5.5/10 | 能证明端侧部署基础，但不证明 SLAM/3D/6D/ROS |
| 对 NPU Runtime 岗位帮助 | 8.5/10 | 与 runtime、delegate、driver 等待路径高度相关 |
| 对 Linux BSP 岗位帮助 | 5.5/10 | cache/linker/系统意识可迁移，但没有 Linux kernel/V4L2 直接证据 |

### 13.1 最适合帮助进入的岗位

- 端侧 AI 部署工程师。
- NPU Runtime / NN SDK / 推理引擎工程师。
- 嵌入式 AI 软件工程师。
- 偏 C++ 工程化和端侧部署的工业视觉算法工程师。
- SoC SDK / NPU Driver 相关系统软件岗位。

### 13.2 最不适合用来证明的能力

- 真实业务模型算法能力。
- 真实工业视觉数据集精度。
- 机器人 3D 感知、点云、6D 位姿、机械臂抓取。
- Linux Camera/V4L2/DMA-BUF 驱动经验。
- 生产级长期稳定性和功耗优化。

### 13.3 在简历项目组合中的位置

建议作为“底层部署/Runtime/嵌入式 AI”主项目，搭配一个“真实视觉算法/机器人感知”项目。组合逻辑是：

```text
项目 1：TinyCNN ExecuTorch Ethos-U55 -> 证明模型落板、Runtime、NPU、嵌入式系统能力
项目 2：真实视觉/机器人感知项目 -> 证明数据、算法、任务指标和应用场景能力
```
## 14. 最终结论

### 14.1 这个项目真正最值钱的部分是什么

最值钱的是跨层闭环：从自定义 PyTorch TinyCNN 到 PT2E/TOSA/Vela/PTE，再到 E84 RT-Thread BSP 中的 ExecuTorch Runtime、Ethos-U55 IRQ/semaphore/cache、linker/GOT 修复，最后用 E84 float bits 与 FVP 输出做自动对账。它的价值集中在“端侧 AI Runtime 和嵌入式系统工程”，不在 TinyCNN 算法本身。

### 14.2 能否称为完整技术闭环

可以有限度地称为：**固定随机权重 TinyCNN 的端侧部署验证闭环**。

不能称为：真实业务 AI 产品闭环、通用多模型部署闭环、生产级闭环。

### 14.3 能否称为生产级闭环

不能。理由是：没有真实数据集、没有长期压力测试、没有功耗数据、没有纯 NPU 时间拆分、没有多模型/动态输入、没有生产级错误恢复，也仍依赖 WSL 预构建静态库。

### 14.4 能否支撑端侧 AI / Runtime 岗位

能，而且是本项目最强方向。证据来自 `rt_ai_executorch_runtime.cpp` 的真实 Runtime 生命周期、`rt_ai_executorch_ethosu_psoc.c` 的平台适配、E84 串口 PASS、FVP/E84 自动对账和 linker/静态库问题解决。

### 14.5 能否支撑工业视觉部署岗位

能支撑“工业视觉模型端侧部署/C++ 推理工程化”方向，但不能支撑“工业视觉算法精度/真实检测任务”方向。简历中应强调部署链路和板端验证，避免写真实工业缺陷检测、目标检测 mAP 或摄像头 TinyCNN 闭环。

### 14.6 对机器人感知算法岗位的帮助和局限

帮助：证明能把视觉模型和 NPU Runtime 落到资源受限端侧系统，理解 buffer、cache、异构执行和数值回归。

局限：没有 ROS 2、RGB-D、点云、SLAM、定位、6D 位姿、手眼标定和机械臂抓取。对机器人感知算法岗位只能作为底层部署能力补充。

### 14.7 后续应补的项目

最建议补一个 **真实视觉模型的端侧部署项目**：小型分类或检测模型，包含真实数据集、训练/验证指标、导出/量化、板端或 Linux NPU 部署、摄像头输入、输出展示、连续推理、错误路径和数值回归。若目标转机器人，再在此基础上接 ROS 2、RGB-D/点云和 6D pose。

### 14.8 面试中应主讲的三条技术主线

1. 模型编译主线：TinyCNN -> PT2E INT8 -> Ethos-U delegate -> TOSA/Vela -> PTE -> FVP。
2. Runtime 主线：`BufferDataLoader -> Program::load -> MethodMeta -> planned buffers -> MemoryManager -> load_method -> tensor binding -> Method::execute()`。
3. 板端系统主线：PTE artifact 校验、SCons 静态库/注册 TU、`.got/.got.plt` 与 copy table、Ethos-U55 IRQ/semaphore/cache、E84/FVP 对账。

### 14.9 简历中应避免的夸大表述

不要写：

- “实现生产级 RT-AK ExecuTorch Backend”。
- “完成真实工业视觉模型部署并验证准确率”。
- “Float Bit-Exact”。
- “Ethos-U55 纯 NPU 延迟 37 ms”。
- “支持任意模型/多模型/动态输入”。
- “完成摄像头到 TinyCNN ExecuTorch 的实时视觉闭环”。
- “已迁移到 RKNN/TensorRT/Jetson/BM1688/ROS 2”。
- “TinyCNN 是真实手势识别或真实业务模型”。

推荐写：

- “固定 TinyCNN benchmark 的端侧部署验证”。
- “E84 真板 `Method::execute()` 端到端返回约 37 ms”。
- “E84/FVP Top-1 一致，四个输出在 `1e-6` 内数值一致”。
- “完成 BSP-specific ExecuTorch Runtime 路径，不宣称通用生产后端”。

### 14.10 推荐最终项目名称和简历版本

推荐项目名称：**PSoC Edge E84 ExecuTorch Runtime 移植与 Ethos-U55 端侧推理验证**。

推荐简历版本：优先使用版本 A“端侧 AI / NPU Runtime”。投工业视觉部署岗位时，用版本 B，但明确“部署验证”而不是“算法精度”。投嵌入式/BSP/SoC SDK 岗位时，用版本 C，并把 linker/GOT、IRQ/semaphore、cache 和 SCons 静态库顺序放到前两条。

## 15. 可直接放入简历的推荐版

项目名称：PSoC Edge E84 ExecuTorch Runtime 移植与 Ethos-U55 端侧推理验证

项目描述：基于 PyTorch/ExecuTorch 构建固定 TinyCNN 的 PT2E INT8 -> TOSA/Vela -> PTE 编译链，并在 PSoC Edge E84 CM55 + Ethos-U55 RT-Thread BSP 上完成 ExecuTorch Runtime 移植、真板推理和 FVP 数值对账。

主要工作：

- 构建 TinyCNN `torch.export -> PT2E INT8 -> Ethos-U partition -> TOSA/Vela -> PTE` 链路，验证 1 个 delegated subgraph、Vela `7` 个 NPU operators、`0` 个 Vela CPU operators。
- 移植 ExecuTorch Runtime 到 E84 BSP，打通 `Program::load`、`MethodMeta`、planned buffers、`MemoryManager`、Tensor 绑定和 `Method::execute()`。
- 实现 Ethos-U55 平台适配，接入 IRQ 38、RT-Thread semaphore/mutex、cache clean/invalidate、U55 上电与 deinit。
- 解决静态注册 TU 丢弃、静态库顺序和 `.got/.got.plt` 启动复制问题，完成 `rt-thread.elf`/`rtthread.hex` 构建与真板运行。
- 保存 E84 串口 float bits，与 Corstone-300 FVP 输出自动对账，Top-1 均为 `1`，最大绝对误差 `4.99e-7`。

项目成果：E84 真板日志显示 `execute done status=0` 和 `[TinyCNN] inference PASS`；当前结论限定为固定输入/固定随机权重 TinyCNN 的部署验证，不声明真实数据集准确率、Float Bit-Exact 或生产级稳定性。

技术栈：PyTorch、ExecuTorch、PT2E、TOSA、Vela、Ethos-U55、C/C++17、RT-Thread、SCons、Cortex-M55、PSoC Edge E84、FVP、Python。