# TinyCNN ExecuTorch Ethos-U55 真实执行调用链与线程上下文

本文只记录源码、MAP/ELF、linker script 和现有日志能支撑的执行链。项目价值、求职定位和通用概念不在本文范围内。

## 证据边界

- E84 真板串口日志：`C:\tinycnn\tinycnn-executorch\tinycnn\reports\e84_first_inference_serial.log:1-26`。其中 `pre-call tick=9095`、`post-call tick=9132 status=0` 只证明 `Method::execute()` 外层区间约 37 ms，不能证明这是纯 NPU 延迟。
- MSH 命令入口和 TinyCNN demo glue：`C:\tinycnn\tinycnn-executorch\rtak_plugin_executorch\backend_executorch\src\rt_ai_executorch_backend.c:215-351`。
- RT-AK ExecuTorch runtime port：`C:\tinycnn\tinycnn-executorch\rtak_plugin_executorch\backend_executorch\src\rt_ai_executorch_runtime.cpp:522-719`。
- ExecuTorch executor dispatch：`\\wsl$\Ubuntu-22.04\home\zwb\work\ethosu_tinycnn\executorch\runtime\executor\method.cpp:146-150`, `:1517-1523`, `:1694-1758`。
- Ethos-U delegate：`\\wsl$\Ubuntu-22.04\home\zwb\work\ethosu_tinycnn\executorch\backends\arm\runtime\EthosUBackend.cpp:121-278` 和 `EthosUBackend_Cortex_M.cpp:67-166`。
- PSoC E84 Ethos-U platform port：`C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\applications\rt_ai_tinycnn_executorch\rt_ai_executorch_ethosu_psoc.c:340-400`。
- Ethos-U core driver：`\\wsl$\Ubuntu-22.04\home\zwb\work\ethosu_tinycnn\executorch\backends\arm\third-party\ethos-u-core-driver\src\ethosu_driver.c:345-403`, `:539-578`, `:730-744`。
- RT-Thread semaphore：`C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\rt-thread\src\ipc.c:502-596`, `:645-692`, `:209-223`。

## 端到端调用链

| 步骤 | 模块 | 文件/函数/行号 | 运行上下文 | 输入对象 | 输出对象 | 阻塞点 | 返回条件 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | FinSH/MSH demo | `tinycnn_run()` -> `tinycnn_run_once(1, 1, 0, 0)`，`backend.c:344-351` | MSH shell 线程。线程名/优先级/栈深度当前日志未打印，无法确认。 | MSH 命令，无模型参数。 | demo status。 | 无。 | `tinycnn_run_once()` 返回。真板日志入口为 `msh />tinycnn_run`，见 `e84_first_inference_serial.log:1`。 |
| 2 | TinyCNN demo | `tinycnn_run_once()`，`backend.c:215-337` | 同一 MSH 线程。 | 固定 demo 流程。 | init/input/fill/run/output/deinit 状态。 | 只在 `rt_ai_executorch_run()` 内部可能阻塞。 | 成功时打印 PASS。当前源码 PASS 格式含 `execute_ms/top1`，`backend.c:337-339`；现有真板日志仅有 `[TinyCNN] inference PASS`，见 `e84_first_inference_serial.log:26`，说明日志与当前源码可能非同一次精确构建。 |
| 3 | RT-AK C API | `rt_ai_executorch_init()`，`backend.c:111-126`；配置解析 `rt_ai_executorch_resolve_config()`，`backend.c:49-83` | MSH 线程。 | `config == 0`。 | `g_config` 指向 resolved config。 | 无。 | runtime ready 时调用 `rt_ai_executorch_runtime_init(g_config)`，否则返回 `RT_AI_EXECUTORCH_ENOSYS`。 |
| 4 | TinyCNN embedded PTE 选择 | `backend.c:63-71` | MSH 线程。 | `rt_ai_tinycnn_model_data`、`rt_ai_tinycnn_model_data_len`。 | `model_name="tinycnn"`、PTE 指针和大小。 | 无。 | 缺少 PTE 时 `backend.c:75-78` 返回 `RT_AI_EXECUTORCH_EINVAL`。 |
| 5 | Runtime init | `rt_ai_executorch_runtime_init()`，`runtime.cpp:522-677` | MSH 线程。 | PTE 指针/大小。 | `RuntimeContext g_ctx`，Program, Method, allocators, tensor bindings。 | 无硬件等待。 | 任一步失败走 `reset_and_return`，成功后 `g_ctx.initialized=true`，`runtime.cpp:671-677`。 |
| 6 | Ethos-U platform init | runtime 调 `rt_ai_executorch_ethosu_platform_init()`，`runtime.cpp:538-539`；PSoC 实现 `psoc.c:348-400` | MSH 线程。 | PSoC U55 base/IRQ 配置。 | Core driver 实例和 NVIC IRQ 注册。 | 无。 | `Cy_SysInt_Init()` 成功、`NVIC_EnableIRQ()`、`Cy_SysEnableU55(true)`、`ethosu_init()` 成功。真板日志显示 `irq=38 base=0x44600000`，见 `e84_first_inference_serial.log:3-4`。 |
| 7 | ExecuTorch runtime global init | `executorch::runtime::runtime_init()`，`runtime.cpp:552` | MSH 线程。 | 无。 | ExecuTorch runtime 全局初始化。 | 无。 | 无错误码返回。 |
| 8 | Ethos-U backend 注册确认 | `executorch_delegate_EthosUBackend_registered()`，`runtime.cpp:23`, `:234`；注册发生在 `EthosUBackend.cpp:425-433` | MSH 线程。 | Backend registry。 | EthosUBackend 可被 Method 加载。 | 无。 | 非 `Error::Ok` 时 runtime init 返回错误，见 `runtime.cpp:559-564`。 |
| 9 | PTE 加载 | `BufferDataLoader` 和 `Program::load()`，`runtime.cpp:566-574` | MSH 线程。 | PTE buffer。 | `Program`。 | 无。 | `Program::load()` 成功。真板日志 `runtime_init model=tinycnn pte=... bytes=31696`，见 `e84_first_inference_serial.log:5`。 |
| 10 | Method 选择 | `num_methods()` 检查与 `get_method_name(0)`，`runtime.cpp:577-590` | MSH 线程。 | Program。 | `g_ctx.method_name`。 | 无。 | 固定选择第 0 个 method。真板日志为 `method=forward`，见 `e84_first_inference_serial.log:6`。 |
| 11 | 内存准备 | `method_meta()`，`MemoryAllocator`，planned buffers，`MemoryManager`，`runtime.cpp:594-650` | MSH 线程。 | method pool, temp pool, MethodMeta。 | planned spans, allocators, memory manager。 | 无。 | planned buffer count 不超过 `RT_AI_EXECUTORCH_MAX_PLANNED_BUFFERS`，每个 planned buffer 分配成功。 |
| 12 | Method 加载和 IO 绑定 | `load_method()`，`runtime.cpp:653-659`；`bind_input_tensor()`，`runtime.cpp:237-278`；`bind_output_tensor()`，`runtime.cpp:426-460` | MSH 线程。 | memory manager, method name。 | input0/output0 pointer and size。 | 无。 | 成功绑定 tensor。真板日志 input0 `0x64480000 bytes=110592`、output0 `0x64480000 bytes=16`，见 `e84_first_inference_serial.log:8-9`。 |
| 13 | 输入填充 | `rt_ai_executorch_runtime_fill_input_ones()` -> `fill_input0_with_ones()`，`runtime.cpp:687-688`, `:319-324`；demo 调用在 `backend.c:269` | MSH 线程。 | input0 tensor。 | input0 内容写为 ones。 | 无。 | 填充函数返回 OK。真板日志见 `e84_first_inference_serial.log:12`。 |
| 14 | demo 计时外壳 | `tick_start = rt_tick_get_millisecond(); rt_ai_executorch_run(); tick_end = ...`，`backend.c:282-285` | MSH 线程。 | 当前绑定输入。 | `execute_ms`。 | 由 runtime run 内部决定。 | `rt_ai_executorch_run()` 返回。 |
| 15 | Runtime run | `rt_ai_executorch_runtime_run()`，`runtime.cpp:691-719` | MSH 线程。 | `g_ctx.method`。 | Method status, temp allocator reset, output rebinding。 | `g_ctx.method.get().execute()`，`runtime.cpp:707`。 | `Method::execute()` 返回 `Error::Ok` 后，`runtime.cpp:710` reset temp allocator，`runtime.cpp:719` 重新绑定输出。真板日志见 `e84_first_inference_serial.log:14-17`。 |
| 16 | ExecuTorch Method execute | `Method::execute()` 主循环，`method.cpp:1694-1758` | MSH 线程。 | loaded Method values/chains/instructions。 | 按 instruction 执行后的 EValue。 | 遇到 DelegateCall 时进入 backend。 | 所有 instructions 执行完返回 OK；超过 `ET_MAX_INSTRUCTIONS` 报错，见 `method.cpp:41-53`, `:1734-1749`。 |
| 17 | Delegate instruction dispatch | `execute_instruction()` 创建 `BackendExecutionContext` 并调用 `delegates_[delegate_idx].Execute(...)`，`method.cpp:1517-1523`；`BackendDelegate::Execute()` 调 `backend_->execute(...)`，`method.cpp:146-150` | MSH 线程。 | Delegate args, temp allocator。 | Backend return status。 | 进入 Ethos-U backend execute。 | `backend_->execute()` 返回。 |
| 18 | Ethos-U Backend execute | `EthosUBackend::execute()`，`EthosUBackend.cpp:121-278` | MSH 线程。 | Delegate handle, processed Vela payload, EValue args。 | Ethos-U scratch、input copy、platform execute status。 | `platform_execute()`，`EthosUBackend.cpp:271-278`。 | `platform_execute()` 返回后结束 backend execute。 |
| 19 | Vela payload 和 scratch | `vela_bin_read()`，`EthosUBackend.cpp:153-155`；input/output count `:162-165`；scratch allocation `:170-176`；input copy `:194-248` | MSH 线程。 | Vela binary, temp allocator, input tensors。 | `ethosu_scratch` 和 scratch 内输入区域。 | 无硬件等待。 | scratch 分配成功、input memcpy 完成。 |
| 20 | Cortex-M platform execute | `platform_execute()`，`EthosUBackend_Cortex_M.cpp:67-166` | MSH 线程。 | Vela handles, scratch, args。 | Ethos-U driver result, output tensor copy。 | `ethosu_invoke_v3()`，`EthosUBackend_Cortex_M.cpp:106-113`。 | invoke 返回 0 后，`EthosUBackend_Cortex_M.cpp:123-166` 从 scratch 拷 output 回 EValue tensor。 |
| 21 | Driver reservation | `ethosu_reserve_driver_ex()` -> `ethosu_reserve_driver()`，`EthosUBackend_Cortex_M.cpp:39-42`, `:88-89`；core driver `ethosu_reserve_driver()`，`ethosu_driver.c:747-752` | MSH 线程。 | global registered driver list。 | reserved driver pointer。 | global semaphore 可能阻塞。 | 有可用 driver。当前只有一个静态 driver，见 `psoc.c:65`。 |
| 22 | Command submit | `ethosu_invoke_v3()`，`ethosu_driver.c:730-744`；`ethosu_invoke_async()` 解析 payload 后进入 `handle_command_stream()`，`ethosu_driver.c:345-383` | MSH 线程。 | command stream, base addresses: weights, scratch, fast scratch。 | NPU job started。 | `ethosu_wait(drv, true)`，`ethosu_driver.c:744`。 | `handle_command_stream()` 中 cache clean 后 `ethosu_dev_run_command_stream()` 提交，见 `ethosu_driver.c:368-383`。 |
| 23 | 等待 U55 完成 | `ethosu_wait()`，`ethosu_driver.c:539-578`；driver semaphore take 在 `:560` | MSH 线程被挂起。 | driver semaphore。 | wait return status。 | `ethosu_semaphore_take(drv->semaphore, ETHOSU_SEMAPHORE_WAIT_INFERENCE)`。 | semaphore 被 IRQ give，或 timeout/error。默认头文件将 wait inference 定义成 forever，`ethosu_driver.h:46-47`；PSoC port 将 forever 转成 5000 ms，`psoc.c:84-90`。 |
| 24 | RT-Thread sem wait | PSoC `ethosu_semaphore_take()` -> `rt_sem_take()`，`psoc.c:164-174`；RT-Thread `_rt_sem_take()`，`ipc.c:502-596` | MSH 线程。 | RT semaphore object。 | 线程挂起/恢复。 | 当 `sem->value == 0` 且 timeout 非 0，当前线程被挂起并 `rt_schedule()`，见 `ipc.c:525-528`, `:549`, `:580`。 | 被恢复后若 `thread->error == RT_EOK` 则成功返回；非 OK 返回 `thread->error`，见 `ipc.c:582-584`, `:591`。 |
| 25 | U55 IRQ 38 | PSoC IRQ handler `rt_ai_executorch_ethosu_irq_handler()`，`psoc.c:340-344` | IRQ 上下文。 | NVIC IRQ 38。 | 调 core driver IRQ handler。 | 无线程阻塞。 | 若 `g_executorch_ethosu_initialized` 为 true，调用 `ethosu_irq_handler(&g_executorch_ethosu_driver)`。IRQ 38 由真板日志证明，`e84_first_inference_serial.log:3-4`。 |
| 26 | Core driver IRQ handler | `ethosu_irq_handler()`，`ethosu_driver.c:391-403` | IRQ 上下文。 | `struct ethosu_driver *drv`。 | job state/result, semaphore release。 | 无。 | 设置 `drv->job.state = ETHOSU_JOB_DONE`，`drv->job.result` 取决于 `ethosu_dev_handle_interrupt()`，然后 `ethosu_semaphore_give(drv->semaphore)`，见 `ethosu_driver.c:397-403`。 |
| 27 | RT semaphore release | PSoC `ethosu_semaphore_give()` -> `rt_sem_release()`，`psoc.c:177-190`；RT-Thread `rt_sem_release()`，`ipc.c:645-692` | IRQ 上下文调用 release。 | driver semaphore。 | 等待线程进入 ready 队列。 | 无。 | 若 suspend list 非空，`_ipc_list_resume()`，`ipc.c:666-670`；`_ipc_list_resume()` 设置 `thread->error = RT_EOK` 并 `rt_thread_resume(thread)`，`ipc.c:209-223`；随后 `rt_schedule()`，`ipc.c:688-690`。 |
| 28 | wait 返回和逐层返回 | `ethosu_wait()` -> `ethosu_invoke_v3()` -> `platform_execute()` -> `EthosUBackend::execute()` -> `BackendDelegate::Execute()` -> `Method::execute()` -> `rt_ai_executorch_runtime_run()` -> demo | MSH 线程恢复运行。 | semaphore success and job result。 | status 0 and output tensor。 | 无。 | `ethosu_wait()` 在 semaphore take 后执行 cache invalidate，`ethosu_driver.c:578`，job OK 时返回 0；真板日志 `post-call tick=9132 status=0` 证明 `Method::execute()` 已返回 OK，见 `e84_first_inference_serial.log:15`。 |

## IRQ 如何最终使 `Method::execute()` 返回

仓库事实：

1. runtime 在 `runtime.cpp:707` 同步调用 `g_ctx.method.get().execute()`，调用线程停在这个调用栈里。
2. Method 的 delegate instruction 在 `method.cpp:1517-1523` 调 `delegates_[delegate_idx].Execute(...)`，而 `BackendDelegate::Execute()` 在 `method.cpp:146-150` 调 `backend_->execute(...)`。
3. Ethos-U backend 在 `EthosUBackend.cpp:271-278` 调 `platform_execute()`；Cortex-M 实现在 `EthosUBackend_Cortex_M.cpp:106-113` 调 `ethosu_invoke_v3()`。
4. `ethosu_invoke_v3()` 在 `ethosu_driver.c:744` 调 `ethosu_wait(drv, true)`；`ethosu_wait()` 在 `ethosu_driver.c:560` 对 driver semaphore 执行 take。
5. PSoC port 的 `ethosu_semaphore_take()` 在 `psoc.c:164-174` 转成 `rt_sem_take()`；RT-Thread 在 `_rt_sem_take()` 中若 semaphore 不可用，会挂起当前线程并调度出去，见 `ipc.c:525-528`, `:549`, `:580`。
6. U55 完成后触发 IRQ 38。PSoC handler `psoc.c:340-344` 调 core `ethosu_irq_handler()`。
7. core `ethosu_irq_handler()` 在 `ethosu_driver.c:397-403` 处理中断状态、设置 job done/result，并 `ethosu_semaphore_give(drv->semaphore)`。
8. PSoC `ethosu_semaphore_give()` 在 `psoc.c:177-190` 调 `rt_sem_release()`；RT-Thread 在 `ipc.c:666-670` 恢复等待链表上的线程，`_ipc_list_resume()` 在 `ipc.c:216-221` 将 `thread->error` 置为 OK 并 resume 线程。
9. 被恢复的 MSH 线程从 `rt_sem_take()` 返回到 `ethosu_wait()`，`ethosu_wait()` 做 cache invalidate 后在成功路径返回 0，见 `ethosu_driver.c:578` 和 `:600-608`。
10. 返回值逐层回到 `runtime.cpp:708-719`，因此 `Method::execute()` 外层 tick 能打印 `status=0` 并重新绑定 output。

工程推断：

- 该链路说明 IRQ 是 `Method::execute()` 返回的必要完成信号之一，因为当前 driver 的同步 invoke 以 semaphore wait 作为阻塞点，且 semaphore give 发生在 IRQ handler 内。
- 当前日志没有 IRQ entry/exit 时间戳，也没有线程名/优先级，所以 IRQ 延迟、调度延迟、线程恢复耗时均无法确认。

尚未证明：

- 没有硬件 trace 证明某次 `pre-call tick=9095` 到 `post-call tick=9132` 中 IRQ 具体发生在哪个微秒点。
- 没有日志证明 `rt_sem_release()` 是否在 ISR 中立即切换上下文，还是延迟到中断退出后调度。
- 没有真板日志证明 `ethosu_dev_handle_interrupt()` 返回 true 的内部寄存器状态。

## 高价值面试追问答案

**Q1: `Method::execute()` 为什么会等 U55 IRQ？**  
A: `Method::execute()` 本身是 ExecuTorch executor 的同步执行入口。TinyCNN PTE 中存在 delegate instruction，executor 在 `method.cpp:1517-1523` 调到 `BackendDelegate::Execute()`，再由 `method.cpp:146-150` 调 Ethos-U backend。Ethos-U backend 最终在 `EthosUBackend_Cortex_M.cpp:106-113` 调 `ethosu_invoke_v3()`，core driver 在 `ethosu_driver.c:744` 进入 `ethosu_wait(drv, true)`，并在 `ethosu_driver.c:560` 阻塞等待 driver semaphore。U55 IRQ handler 在 `ethosu_driver.c:397-403` give 这个 semaphore，所以等待线程恢复后 `Method::execute()` 才能逐层返回。

**Q2: 37 ms 是不是纯 NPU 时间？**  
A: 不是。37 ms 来自 runtime 在 `runtime.cpp:706-708` 记录 `Method::execute()` 前后 tick，真板日志为 `9095 -> 9132`，见 `e84_first_inference_serial.log:14-15`。这个区间包含 executor dispatch、delegate 解析、temp scratch 分配、input memcpy、cache clean、命令提交、NPU 等待、IRQ 唤醒、cache invalidate、output copy 和返回处理，不能称为纯 NPU latency。

**Q3: input/output 地址相同是否说明 NPU 零拷贝？**  
A: 不能这样说。真板日志证明 input0 和 output0 都是 `0x64480000`，见 `e84_first_inference_serial.log:8-9`；ELF 符号证明 `g_method_pool` 起始地址是 `0x64480000`。这说明 ExecuTorch planned/method 内存里 input/output tensor 复用了同一地址。但 Ethos-U delegate 仍在 `EthosUBackend.cpp:194-248` 把 input tensor 拷入 Ethos-U scratch，并在 `EthosUBackend_Cortex_M.cpp:123-166` 把 output 从 scratch 拷回 output tensor，所以这不是完整端到端零拷贝。

**Q4: `CPU operators = 0` 能否解释为应用 CPU 不工作？**  
A: 不能。相关报告只描述 Vela delegated network 内 CPU fallback operator 数为 0，如 `baseline_summary.md:51` 和 `delegation_report.md:24`。当前调用链中 CPU 仍负责 MSH、runtime init、executor dispatch、delegate 解析、memcpy、cache maintenance、driver submit、semaphore wait 和 output copy。

**Q5: 当前已经是通用生产级 Backend 吗？**  
A: 不是。调用链是可运行的 TinyCNN/E84 集成路径，但 runtime 仍是单例 `g_ctx`，默认 embedded TinyCNN PTE，固定第 0 个 method，公开 C API 只返回 input0/output0，详见 `runtime.cpp:177`, `backend.c:63-71`, `runtime.cpp:584`, `runtime.cpp:680-726`。
