# TinyCNN ExecuTorch Ethos-U55 推理性能拆解方案

本文不把当前约 37 ms 描述为纯 NPU 延迟。它是 `Method::execute()` 外层区间，包含 CPU dispatch、delegate、cache、driver wait、IRQ 和 output copy 等阶段。

## 已有真板计时事实

仓库事实：

- demo 外层计时在 `backend.c:282-285`，包住 `rt_ai_executorch_run()`。
- runtime debug 计时在 `runtime.cpp:706-708`，包住 `g_ctx.method.get().execute()`。
- E84 真板日志显示 `pre-call tick=9095`、`post-call tick=9132 status=0`，见 `e84_first_inference_serial.log:14-15`。这只能说明 `Method::execute()` 区间约 37 ms。
- `rt_ai_executorch_runtime_run()` 在 `Method::execute()` 返回后还会 reset temp allocator 并重新 bind output，见 `runtime.cpp:710-719`。

工程推断：

- 如果 `backend.c:282-285` 和 `runtime.cpp:706-708` 使用同一毫秒 tick，二者都只能给粗粒度毫秒级观察。
- 37 ms 区间至少包含 `Method::execute()` 主循环、delegate instruction、Ethos-U backend execute、Vela payload 解析、input memcpy、cache clean、command submit、semaphore wait、IRQ 唤醒、cache invalidate、output copy。

尚未证明：

- 当前没有 E84 硬件 cycle counter、硬件 timer 或 Ethos-U PMU 日志。
- 当前没有每阶段时间戳，不能拆分 NPU 执行、IRQ latency、cache maintenance 和 memcpy 各自耗时。

## 初始化、首次推理、稳定态的边界

| 阶段 | 当前代码边界 | 包含内容 | 现有证据 | 当前缺口 |
| --- | --- | --- | --- | --- |
| 一次性初始化 | `rt_ai_executorch_init()` -> `rt_ai_executorch_runtime_init()`，`backend.c:249-254`, `runtime.cpp:522-677` | PSoC platform init, `runtime_init()`, Ethos-U backend registration, `Program::load()`, method selection, method meta, pool setup, planned buffer allocation, `load_method()`, input/output bind | 真板日志 `platform init`, `runtime_init`, `method`, `input0/output0`, `init complete`，见 `e84_first_inference_serial.log:3-10` | 没有各子阶段耗时；没有 planned buffer size 和 allocator watermark |
| 首次推理 | `rt_ai_executorch_runtime_fill_input_ones()` + `rt_ai_executorch_run()` + output read，`backend.c:269`, `:282-310` | input fill, Method execute, output bind/top1/dump | 真板日志 `pre-call/post-call` 和 output dump，见 `e84_first_inference_serial.log:12-25` | 无法区分冷 cache、首次 delegate 解析、driver 状态影响 |
| 稳定态推理 | 当前没有 init-once loop | 单次 init 后重复 fill/run/get_output | 无现有 E84 稳定态日志 | 需要新增 bench 命令或临时 instrumentation |
| 现有 loop 命令 | `tinycnn_run_loop()`，`backend.c:374-456` | 每轮调用 `tinycnn_run_once(0,0,...)`，见 `backend.c:394` | 可收集 min/max/avg，见 `backend.c:445-452` | 每轮都会 init/deinit，不是稳定态；没有 p95；没有 per-phase 统计 |

## 精确埋点位置

建议所有埋点统一记录 `phase_id`, `iter`, `tick_ms`, `cycle`, `status`。如果使用 DWT cycle counter，需要先确认 Cortex-M55 上 DWT 已启用并记录 core clock。

| 目标阶段 | 起点 | 终点 | 文件/行号 | 能回答的问题 |
| --- | --- | --- | --- | --- |
| demo 总 run | `backend.c:282` 前 | `backend.c:284` 后 | `rt_tick_get_millisecond()` 包住 `rt_ai_executorch_run()` | demo 看到的 run 总耗时 |
| runtime execute | `runtime.cpp:706` 前 | `runtime.cpp:708` 后 | 当前已有 debug log | `Method::execute()` 总耗时 |
| output rebinding | `runtime.cpp:719` 前 | `bind_output_tensor()` 返回后 | `runtime.cpp:719`, `runtime.cpp:426-460` | execute 返回后的 output 读取准备耗时 |
| Method 主循环 | `method.cpp:1694` | `method.cpp:1761` | `Method::execute()` | executor 总 dispatch 耗时 |
| 每条 instruction | `method.cpp:1758` 前后 | `execute_instruction()` 返回 | `method.cpp:1734-1758` | 确认是否只有 DelegateCall，是否有额外 CPU instruction |
| DelegateCall dispatch | `method.cpp:1517` 前 | `method.cpp:1523` 后 | `BackendExecutionContext` + `delegates_[delegate_idx].Execute()` | ExecuTorch delegate 调用外壳耗时 |
| Backend virtual call | `method.cpp:146` 前 | `method.cpp:150` 后 | `backend_->execute(...)` | backend virtual dispatch 耗时 |
| Ethos-U Backend 总耗时 | `EthosUBackend.cpp:121` | `EthosUBackend.cpp:278` 后 | `EthosUBackend::execute()` | Delegate 内总耗时 |
| Vela bin read | `EthosUBackend.cpp:153` 前 | `EthosUBackend.cpp:155` 后 | `vela_bin_read()` | 解析/读取 processed delegate data 耗时 |
| scratch 分配 | `EthosUBackend.cpp:170` 前 | `EthosUBackend.cpp:176` 后 | `temp_allocator->allocate(handles.scratch_data_size, 16UL)` | temp pool 分配耗时和 scratch size |
| input memcpy | `EthosUBackend.cpp:194` loop start | `EthosUBackend.cpp:248` memcpy 后 | `arm_ethos_io_memcpy()` | CPU input copy 耗时 |
| platform execute | `EthosUBackend.cpp:271` 前 | `EthosUBackend.cpp:279` 后 | `platform_execute()` | 包含 reserve driver、invoke、wait、output copy |
| driver reserve | `EthosUBackend_Cortex_M.cpp:88` 前 | `:89` 后 | `ethosu_reserve_driver_ex()` | driver contention/全局 semaphore 耗时 |
| base address setup | `EthosUBackend_Cortex_M.cpp:98` | `:105` | weights/scratch/fast scratch bases | 记录 base/size，用于 cache 范围 |
| invoke_v3 总耗时 | `EthosUBackend_Cortex_M.cpp:106` 前 | `:113` 后 | `ethosu_invoke_v3()` | core driver submit + wait 总耗时 |
| output copy | `EthosUBackend_Cortex_M.cpp:123` loop start | `:166` return 前 | output scratch -> tensor copy | CPU output copy 耗时 |
| command stream parse/submit | `ethosu_driver.c:345` | `:383` 后 | `handle_command_stream()` | 解析 payload、cache clean、power request、submit |
| cache clean | `ethosu_driver.c:368` 前后；PSoC `psoc.c:306-321` | cache clean return | `ethosu_flush_dcache()` | clean ranges 或 fallback whole-cache 耗时 |
| command submit | `ethosu_driver.c:383` 前后 | `ethosu_dev_run_command_stream()` return | core driver | host 提交命令耗时，不等于 NPU 完成 |
| NPU/等待总区间 | `ethosu_driver.c:744` 前 | `ethosu_wait()` 返回 | `ethosu_invoke_v3()` -> `ethosu_wait()` | 包含 semaphore wait、IRQ、invalidate |
| semaphore wait | `ethosu_driver.c:560` 前后；PSoC `psoc.c:164-174` | `rt_sem_take()` return | core driver + RT-Thread | 线程阻塞等待耗时 |
| IRQ entry/exit | `psoc.c:340` entry | `psoc.c:345` exit | PSoC IRQ handler | IRQ latency 起点和 handler duration |
| core IRQ handler | `ethosu_driver.c:391` entry | `:403` 后 | `ethosu_irq_handler()` | device interrupt handling + semaphore give |
| RT semaphore release | `psoc.c:177` entry | `psoc.c:190` exit；RT `ipc.c:645-692` | `rt_sem_release()` | 线程恢复和调度触发耗时 |
| cache invalidate | `ethosu_driver.c:578` 前后；PSoC `psoc.c:323-337` | invalidate return | `ethosu_invalidate_dcache()` | NPU output 可见性维护耗时 |

## 计时源选择

| 计时源 | 当前状态 | 适用范围 | 风险/限制 |
| --- | --- | --- | --- |
| `rt_tick_get_millisecond()` | 已在 `backend.c:282-285` 和 `runtime.cpp:706-708` 使用 | 粗粒度总耗时、100/1000 次 min/avg/max | 毫秒分辨率不足以测 cache clean、IRQ handler、semaphore release；tick 调度粒度会掩盖微小阶段 |
| DWT `CYCCNT` | 当前源码/日志未证明已启用 | CPU dispatch、memcpy、cache maintenance、IRQ handler、wait 前后时间戳 | 需要确认 Cortex-M55 DWT 可用、解锁/启用、core clock；sleep/低功耗可能影响解释 |
| 硬件 timer | 当前未见已接入 | 替代 DWT 做微秒级 wall time | 需要平台 timer API，ISR 中读 timer 要确认安全 |
| Ethos-U PMU | 当前 E84 源码/日志未证明已启用 | NPU 内部 cycle/event | FVP profiler 不是 E84 真板 PMU；不能把 FVP cycles 当真板 |
| ExecuTorch event tracer | 源码有 profiling scope，例如 `EthosUBackend.cpp:121`, `:269-279`，Method 有 event tracer hooks `method.cpp:1694-1758` | 若接入 board sink，可形成统一事件流 | 当前没有真板 event trace sink 日志，不能视为已可用 |

结论：当前 37 ms 只能用 tick 粗略确认。要拆分到 cache/IRQ/NPU，需要 DWT 或硬件 timer；要得到纯 NPU，需要 Ethos-U PMU 或 driver/hardware counter 证据。

## 100/1000 次测试方案

### A. 现有 cold-loop

仓库事实：

- `tinycnn_run_loop()` 解析 count，`backend.c:374-386`。
- 每轮调用 `tinycnn_run_once(0, 0, &execute_ms, &top1)`，`backend.c:394`，因此每轮包含 init/deinit，但 `execute_ms` 本身仍只包住 run。
- 现有 summary 只有 min/max/avg，没有 p95，见 `backend.c:445-452`。

使用方式：

```text
msh />tinycnn_run_loop 100
msh />tinycnn_run_loop 1000
```

解释规则：

- 该结果适合看冷启动重复运行的 `Method::execute()` 粗略波动。
- 不适合称为稳定态吞吐。
- 如果出现 top1 变化，`backend.c:431-433` 会打印变化，但这只覆盖 TinyCNN float4 top1。

### B. 需要新增的 stable-loop

设计目标：

1. `rt_ai_executorch_init(0)` 一次。
2. warmup 5 到 10 次，不纳入统计。
3. 循环 N=100 或 1000 次：fill input -> run -> get output -> top1。
4. `rt_ai_executorch_deinit()` 一次。
5. 每次记录 phase samples：`fill_us`, `method_execute_us`, `delegate_us`, `cache_clean_us`, `submit_us`, `wait_us`, `irq_handler_us`, `cache_invalidate_us`, `output_copy_us`, `bind_output_us`, `total_us`。

统计方式：

- `min = samples[0]` after sort。
- `max = samples[n-1]`。
- `avg = sum / n`，sum 用 64-bit。
- `p95 = samples[ceil(n * 0.95) - 1]` after ascending sort。N=100 时取 index 94；N=1000 时取 index 949。
- 同时记录 error count、top1 mismatch count、first-run sample、warmup excluded count。

输出建议：

```text
[bench] phase=method_execute n=1000 min_us=... avg_us=... max_us=... p95_us=...
[bench] phase=wait n=1000 min_us=... avg_us=... max_us=... p95_us=...
[bench] first method_execute_us=...
[bench] stable method_execute_us p95=...
```

## 37 ms 拆解的当前判断

仓库事实：

- 37 ms 是 `runtime.cpp:706-708` 的 Method execute tick 区间。
- Ethos-U backend 在该区间内执行 `vela_bin_read()`、scratch allocate、input memcpy、`platform_execute()`，见 `EthosUBackend.cpp:153-278`。
- `platform_execute()` 内部还包含 driver reserve、`ethosu_invoke_v3()`、output copy，见 `EthosUBackend_Cortex_M.cpp:88-166`。
- `ethosu_invoke_v3()` 包含 command submit 和 blocking wait，见 `ethosu_driver.c:730-744`。

工程推断：

- 稳定态下，NPU/等待区间可能是主要耗时，但没有分阶段计时前不能定量。
- input tensor 110592 bytes，见 `e84_first_inference_serial.log:8`，input memcpy 和 cache clean 可能不是零成本。
- output 只有 16 bytes，见 `e84_first_inference_serial.log:9`，output copy 本身可能很小，但 cache invalidate 和 wait 返回处理仍需测量。

尚未证明：

- 纯 NPU cycles。
- cache clean/invalidate 分别耗时。
- IRQ latency 和 RT-Thread 调度唤醒耗时。
- cold-run 与 stable-run 的差异。

## 高价值面试追问答案

**Q1: 如何把 37 ms 拆成 Runtime dispatch、Delegate 和 NPU wait？**  
A: 在三层边界同时打点。第一层用 `runtime.cpp:706-708` 包 `Method::execute()`。第二层用 `method.cpp:1517-1523` 包 delegate instruction dispatch。第三层用 `EthosUBackend.cpp:271-278` 包 `platform_execute()`，再在 `ethosu_driver.c:368`, `:383`, `:560`, `:578` 拆 cache clean、submit、wait、invalidate。IRQ 侧用 `psoc.c:340-345` 和 `ethosu_driver.c:391-403` 打点。

**Q2: 为什么 `rt_tick_get_millisecond()` 不够？**  
A: 它能确认 37 ms 级别总耗时，但 cache clean、IRQ handler、semaphore release 可能是微秒级甚至更短。毫秒 tick 会把这些阶段量化成 0 或 1 ms，无法分辨。应使用 DWT cycle counter 或硬件 timer，并记录 core clock。

**Q3: 现有 `tinycnn_run_loop 1000` 能不能代表稳定态？**  
A: 不能。`tinycnn_run_loop()` 每轮调用 `tinycnn_run_once()`，见 `backend.c:394`；`tinycnn_run_once()` 内部 init、run、get output、deinit，见 `backend.c:249-333`。虽然 `execute_ms` 只包住 run，但每轮都经历冷启动上下文，不能代表单次 init 后的稳定态吞吐。

**Q4: 如何证明不是 CPU fallback 在跑模型？**  
A: FVP 报告 `NPU delegations: 1`，见 `fvp_e84_final_compare.log:59`，Vela 报告 `CPU operators = 0`，见 `baseline_summary.md:51` 和 `delegation_report.md:24`。但这只证明 delegated network 内无 Vela CPU fallback，不证明整个应用无 CPU 工作。真板侧还需要在 Ethos-U driver submit/wait/IRQ 链路打点，证明实际走了 U55 IRQ 完成路径。

**Q5: 能否直接使用 Ethos-U PMU？**  
A: 不能直接声称可用。当前 E84 源码和日志没有 PMU 初始化、读取或输出证据。可以作为下一步方案，但必须先确认 core driver/平台是否暴露 PMU，或添加读取逻辑并用真板日志证明。
