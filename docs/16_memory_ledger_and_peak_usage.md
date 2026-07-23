# TinyCNN ExecuTorch Ethos-U55 内存账本与峰值使用

本文只记录可由源码、配置、linker script、ELF/MAP 和现有日志支撑的内存事实。没有证据的数字标为“无法确认”。FVP allocator 统计只作为 FVP 证据，不当成 E84 真板测量。

## 证据边界

- 配置宏：`C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\rtconfig.h:404-417`，其中 pool 和 IO 上限见 `:410-413`。
- Linker script memory/section：`C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\board\linker_scripts\link.ld:48`, `:55-64`, `:341-393`, `:409-430`, `:461-488`。
- ELF section：`arm-none-eabi-size -A -x C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\rt-thread.elf` 输出。
- MAP：`C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\rtthread.map:8103-8108`, `:12348-12481`, `:12748-12766`, `:12860-12924`, `:12944-12974`。
- ELF symbols：`arm-none-eabi-nm -C -S --size-sort C:\tinycnn\Edgi_Talk_M55_DEEPCRAFT_Deploy_Vision\rt-thread.elf` 输出。
- E84 真板日志：`C:\tinycnn\tinycnn-executorch\tinycnn\reports\e84_first_inference_serial.log:5-17`。
- FVP 统计：`C:\tinycnn\tinycnn-executorch\tinycnn\reports\fvp_e84_final_compare.log:42`, `:89-94`，只用于标注 FVP。

## 物理内存区域与 section

| 区域 | 地址/大小 | Linker 证据 | ELF/MAP 事实 | 结论 |
| --- | --- | --- | --- | --- |
| `m55_data_INTERNAL` | `0x20000000`, `0x00040000` | `link.ld:55` | `.data 0x4820 @0x20000000`，`.noinit 0x98 @0x20004820`，`.bss 0x1143c @0x200048b8`，size 输出；`__StackTop=0x20040000`, `__StackLimit=0x2003f000`，`rtthread.map:12860-12864` | DTCM/内部数据区承载 `.data/.bss/.noinit` 和 4 KiB MSP stack。 |
| `m55_nvm` | `0x60580000`, `0x00800000` | `link.ld:57` | `.app_code_main 0x77af0 @0x60580400`，size 输出；PTE symbol `rt_ai_tinycnn_model_data @0x60588d20 size 0x7bd0`，nm 输出和 `rtthread.map:8103-8108` | 当前 ELF 中 PTE 在 NVM `.rodata`，不是 `.cy_ml_model_data` RAM section。 |
| `m55_data_secondary` | `0x26060000`, `0x00310000` | `link.ld:62` | `.cy_socmem_data 0x192e0 @0x26060000`，`.heap 0x2f6d20 @0x260792e0`，size 输出；`__HeapLimit=0x26370000`，`rtthread.map:12944-12948` | SoCMEM 区域有初始化数据和 linker 保留 heap。实际 heap 峰值无法确认。 |
| `m33_m55_shared_hyperram` | `0x64400000`, `0x00C00000` | `link.ld:60` | `.cy_ml_arena_data 0x100000 @0x64400000`，size 输出；MAP `rtthread.map:12918-12924` | 两个 512 KiB ExecuTorch pool 都在该区。 |
| `gfx_mem` | `0x263B0000`, `0x00150000` | `link.ld:64` | `.cy_ml_input_data 0 @0x263b0000`，`.cy_gpu_buf 0xf8000 @0x263b0000`，size 输出 | 当前 TinyCNN input/output 不在 `.cy_ml_input_data`。 |
| `.cy_ml_model_data` | run `0x260792e0`, size `0` | `link.ld:461-474` | size 输出 `.cy_ml_model_data 0x0`; MAP `rtthread.map:12901-12910` | linker 提供了 ML model data section，但当前 PTE 没放进去。 |

注意：真板日志 `e84_first_inference_serial.log:5` 打印 PTE 地址 `0x60588d70`，而当前 ELF/MAP/nm 记录 `rt_ai_tinycnn_model_data` 为 `0x60588d20`。两者都位于 `m55_nvm`，大小同为 31696，但地址差 `0x50`。这说明“现有日志”和“当前 ELF/MAP”不能证明来自完全同一个二进制；本文对 PTE 物理区域的结论成立，对该次串口运行的精确 PTE 起始地址以日志为准。

## 静态对象账本

| 对象 | 大小 | 地址 | 区域/section | 对齐 | 所有者 | 生命周期 | 证据 |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `g_temp_pool` | `0x80000` = 524288 | `0x64400000` | `.cy_ml_arena_data` / `m33_m55_shared_hyperram` | 16 B section alignment | ExecuTorch temp allocator | 静态全生命周期；每次 execute 后逻辑 reset | `runtime.cpp:48`, `:69-72`; `rtconfig.h:411`; nm 输出；`rtthread.map:12918-12924` |
| `g_method_pool` | `0x80000` = 524288 | `0x64480000` | `.cy_ml_arena_data` / `m33_m55_shared_hyperram` | 16 B section alignment | ExecuTorch method allocator | 静态全生命周期；init/load_method 使用，deinit 只析构 runtime 对象 | `runtime.cpp:48`, `:69-72`; `rtconfig.h:410`; nm 输出 |
| `.cy_ml_arena_data` | `0x100000` = 1048576 | `0x64400000` | shared HyperRAM | section 内 16 B align | runtime pools | 固件运行期间保留 | size 输出；`rtthread.map:12918-12924`; `link.ld:483-488` |
| `RuntimeContext g_ctx` | `0x2a0` = 672 | `0x2000e940` | `.bss` / `m55_data_INTERNAL` | 编译器自然对齐 | RT-AK ExecuTorch runtime | 静态单例；`reset()` 析构内部 slots | `runtime.cpp:117-177`; nm 输出；`rtthread.map:12752-12753` |
| `g_config` | `0x4` | `0x2000e92c` | `.bss` | 无法确认 | C backend | 静态 | `rtthread.map:12748` |
| `g_resolved_config` | `0xc` | `0x2000e930` | `.bss` | 无法确认 | C backend | 静态 | `rtthread.map:12749-12750`; config struct `backend.h:17-22` |
| `g_executorch_ethosu_driver` | `0x48` = 72 | `0x2000ebf0` | `.bss` | 无法确认 | PSoC platform port | 静态；platform init/deinit 清零和注册/注销 | `psoc.c:65`; nm 输出；`rtthread.map:12758-12759` |
| `g_executorch_ethosu_irq_cfg` | `0x8` | `0x2000ec40` | `.bss` | 无法确认 | PSoC platform port | 静态 | `psoc.c:66`; nm 输出；`rtthread.map:12765-12766` |
| `g_executorch_ethosu_ipc_index` | `0x4` | `0x2000ec3c` | `.bss` | 无法确认 | PSoC platform port | 静态 | `psoc.c:67`; nm 输出 |
| `g_executorch_ethosu_initialized` | `0x1` | `0x2000ec38` | `.bss` | 无法确认 | PSoC platform port | 静态 | `psoc.c:68`; nm 输出 |
| `ethosu_mutex`, `ethosu_semaphore`, `registered_drivers` | 各 `0x4` 指针 | `0x20014db8`, `0x20014db4`, `0x20014dbc` | `.bss` | 无法确认 | Ethos-U core driver | 静态指针；实际 RT mutex/sem 对象由 RT-Thread 创建 | nm 输出；core driver init `ethosu_driver.c:410-464` |
| `ethosu_fast_scratch`, `ethosu_fast_scratch_size` | 各 `0x4` | `0x20014db0`, `0x20014dac` | `.bss` | 无法确认 | weak Ethos-U backend globals | 静态；当前未提供 fast scratch buffer | `EthosUBackend.cpp:58-59`; nm 输出 |
| `rt_ai_tinycnn_model_data` | `0x7bd0` = 31696 | ELF `0x60588d20`; E84 log `0x60588d70` | `.rodata` in `.app_code_main` / `m55_nvm` | C array aligned 16 | generated embedded PTE | 静态只读 | generated C `rt_ai_tinycnn_model_data.c:3`; nm 输出；MAP `rtthread.map:8103-8105`; E84 log `:5` |
| `rt_ai_tinycnn_model_data_len` | `0x4` | `0x605908f0` | `.rodata` / `m55_nvm` | 无法确认 | generated embedded PTE | 静态只读 | generated C `rt_ai_tinycnn_model_data.c:2648`; nm 输出；MAP `rtthread.map:8106-8108` |
| `.got/.got.plt` | `.got 0x30`, `.got.plt 0xc`, `.igot.plt 0` | `0x200047e4` 起 | `.data` / `m55_data_INTERNAL` | linker `.data` 4 B align | C++ static/runtime relocation support | startup copy 后常驻 | linker includes GOT in `.data` at `link.ld:388`; MAP `rtthread.map:12475-12481` |

## Runtime 动态分配账本

| 对象 | 来源 | 实际 E84 数字 | 所在 pool/区域 | 生命周期 | 证据状态 |
| --- | --- | ---: | --- | --- | --- |
| planned buffer count | `method_meta_result->num_memory_planned_buffers()` | `1` | method pool | runtime init -> deinit | 真板日志 `e84_first_inference_serial.log:10`;源码 `runtime.cpp:606-617` |
| planned buffer size | `memory_planned_buffer_size(id)` | 无法确认 | method pool | runtime init -> deinit | E84 日志没有打印 size；FVP 同 PTE 日志为 `138240`，见 `fvp_e84_final_compare.log:42`，不能当 E84 实测 |
| Method allocator loaded/input/executor usage | `Program::load_method()` 内部分配 | 无法确认 | method pool | runtime init -> deinit | E84 无 watermark；FVP 为 used `138937`, planned `138240`, loaded `681`, input `16`, executor `0`，见 `fvp_e84_final_compare.log:89-93` |
| input tensor | `bind_input_tensor()` 从 Method 取 input0 tensor | `addr=0x64480000`, `bytes=110592` | method pool 起始地址 | Method lifetime | `runtime.cpp:266-277`; E84 log `:8`; nm `g_method_pool=0x64480000` |
| output tensor | `bind_output_tensor()` 从 Method 取 output0 tensor | `addr=0x64480000`, `bytes=16` | method pool 起始地址 | Method lifetime | `runtime.cpp:448-459`; E84 log `:9`, `:17`; nm `g_method_pool=0x64480000` |
| Ethos-U scratch | `temp_allocator->allocate(handles.scratch_data_size, 16UL)` | 无法确认 | temp pool | delegate execute 内；每 instruction reset | `EthosUBackend.cpp:165-176`; `method.cpp:1600-1602`; E84 未打印 `handles.scratch_data_size` |
| RT mutex/sem objects | `rt_mutex_create`, `rt_sem_create` | 无法确认 | RT heap | `ethosu_init()` -> `ethosu_deinit()` | PSoC wrappers `psoc.c:112-190`; core init `ethosu_driver.c:410-464`; RT object大小/heap分配未统计 |
| MSP stack | linker `__StackSize` | `0x1000` = 4096 | `m55_data_INTERNAL` top | 固件运行期间 | `link.ld:48`, `:423-430`; MAP `rtthread.map:12860-12864` |
| MSH/shell thread stack | RT-Thread thread config | 无法确认 | RT heap 或静态 thread stack | shell thread 生命周期 | 当前未读取到线程创建栈大小日志，无法确认 |
| heap | linker `.heap` | section reservation `0x2f6d20` | `m55_data_secondary` | RT heap 区域 | size 输出；实际峰值分配无法确认 |

## 两个 512 KiB pool 的实际使用量和可缩减判断

仓库事实：

- `rtconfig.h:410-411` 将 method/temp pool 都配置为 524288 bytes。
- runtime static arrays 在 `runtime.cpp:69-72` 声明，并通过 `RT_AI_EXECUTORCH_ARENA_ATTR` 放入 `.cy_ml_arena_data`，该 attribute 在 `runtime.cpp:48` 定义。
- 当前 ELF 中 `g_temp_pool=0x64400000 size=0x80000`，`g_method_pool=0x64480000 size=0x80000`，nm 输出证明。
- 真板日志显示 input0/output0 都在 `0x64480000`，因此它们落在 method pool 起始处，见 `e84_first_inference_serial.log:8-9`。

工程推断：

- method pool 实际 E84 使用量下限至少覆盖 input tensor 的 110592 bytes 和 output tensor 的 16 bytes，但因为 output 与 input 同地址，不能简单相加。
- FVP 同 PTE runner 报告 planned buffer 138240 bytes、method allocator used 138937 bytes，见 `fvp_e84_final_compare.log:42`, `:89-93`。这强烈暗示当前 PTE 的 method planned/metadata 需求远低于 512 KiB，但这仍不是 E84 真板 watermark。
- method pool 最小可缩减值无法由现有 E84 证据确认。工程上可以先测试 256 KiB，再测试 192 KiB，但必须加 allocator watermark 和真板连续推理验证后才能定值。
- temp pool 实际 E84 使用量无法确认，因为 `handles.scratch_data_size` 没有被真板日志打印。FVP 的 `temp_allocator: 2097152` 是 runner temp allocator 容量/配置行，见 `fvp_e84_final_compare.log:94`，不能说明 E84 temp pool 使用了 2 MiB，也不能说明 E84 512 KiB 足够的余量是多少。

尚未证明：

- E84 上 method allocator peak used。
- E84 上 temp allocator peak used 和 `handles.scratch_data_size`。
- pool 缩小后的 100/1000 次稳定态成功率。
- RT heap 峰值和 thread stack 高水位。

## input/output 地址复用依据

仓库事实：

- input 绑定来自 `tensor.mutable_data_ptr()` 和 `tensor.nbytes()`，`runtime.cpp:266-268`。
- output 绑定来自 `tensor.const_data_ptr()` 和 `tensor.nbytes()`，`runtime.cpp:448-450`。
- 真板日志 input0 为 `0x64480000 bytes=110592`，output0 为 `0x64480000 bytes=16`，`e84_first_inference_serial.log:8-9`。
- ELF symbol `g_method_pool` 起始地址为 `0x64480000`，nm 输出证明。

工程推断：

- input/output 地址相同不是 C backend 手工复用同一个 buffer，而是 ExecuTorch planned/method memory 规划让两个 tensor view 落在同一 method pool 地址上。
- 这不是端到端零拷贝。Ethos-U backend 在 `EthosUBackend.cpp:194-248` 将 input tensor 拷到 Ethos-U scratch；`EthosUBackend_Cortex_M.cpp:123-166` 又将 output 从 scratch 拷回 output tensor。

尚未证明：

- PTE 内 memory planning 为什么允许 input/output alias 的具体 liveness 关系。需要解析 PTE memory plan 或在 ExecuTorch loader 中打印 planned buffer offsets。

## 峰值 RAM 估算

仓库事实：

- ExecuTorch/U55 相关静态保留至少包含 `.cy_ml_arena_data 0x100000`、`RuntimeContext 0x2a0`、PSoC driver statics `0x48 + 0x8 + 0x4 + 0x1`、Ethos-U core driver全局指针若干。PTE 在当前 ELF/MAP 中位于 NVM `.rodata`，不占 `.cy_ml_model_data` RAM。
- 完整固件 section reservation 包括 `.data 0x4820`、`.noinit 0x98`、`.bss 0x1143c`、MSP stack `0x1000`、`.cy_socmem_data 0x192e0`、`.heap 0x2f6d20`、`.cy_ml_arena_data 0x100000`、`.cy_gpu_buf 0xf8000`、`.m33_m55_shared_hyperram 0x30e000`，见 size 输出。

工程推断：

- 对当前 TinyCNN runtime 来说，最有意义的“已确认常驻增量”是两个 512 KiB pool，即 1048576 bytes。`g_ctx` 和 driver statics 相对较小，但也常驻在 `.bss`。
- execute 峰值还会使用 temp pool 中 `handles.scratch_data_size`，但这个 scratch 属于已保留的 512 KiB temp pool 内，不是额外 section。
- RT semaphore/mutex 对象和日志/printf 可能消耗 RT heap，但现有证据无法量化。

尚未证明：

- E84 真板实际峰值 RAM。当前缺少 allocator watermark、RT heap watermark、thread stack watermark、DWT/trace 内存事件。
- method pool 和 temp pool 的最小安全值。现有证据只能说 512 KiB 是配置和静态保留，不是实测最小需求。

## 高价值面试追问答案

**Q1: 两个 512 KiB pool 分别干什么？**  
A: method pool 是 `MemoryAllocator` 的长期/方法级分配来源，runtime 在 `runtime.cpp:601-604` 把它传给 `MemoryManager`，planned buffers 在 `runtime.cpp:606-642` 从 method allocator 分配。temp pool 传给 temp allocator，Ethos-U delegate 在 `EthosUBackend.cpp:165-176` 从中分配 `handles.scratch_data_size`，并在 `method.cpp:1600-1602` 每条 instruction 后 reset。

**Q2: method pool 最少能缩到多少？**  
A: E84 真板无法确认。FVP 同 PTE 显示 method allocator used 138937 bytes，见 `fvp_e84_final_compare.log:89-93`，但这不是 E84 实测。真板上必须打印 method allocator watermark 和 planned buffer size，再跑 100/1000 次，才能给出最小值。没有这些证据时只能建议 256 KiB、192 KiB 作为实验点，不能写成结论。

**Q3: PTE 占 RAM 吗？**  
A: 当前 ELF/MAP 里 PTE symbol 在 `0x60588d20` 的 `.rodata`/NVM，`rtthread.map:8103-8108`；`.cy_ml_model_data` section size 是 0，size 输出和 `rtthread.map:12901-12910` 都证明没有把 PTE 放到该 RAM section。真板日志的 PTE 地址 `0x60588d70` 也在 `m55_nvm` 区域。

**Q4: input/output 同地址是不是 bug？**  
A: 不能直接判定为 bug。日志和 ELF 说明它们都指向 method pool 起点 `0x64480000`，且 output 只有 16 bytes。是否安全取决于 PTE memory plan 的 liveness。当前推理 PASS，说明该模型该次执行没有暴露错误，但 memory plan alias 的具体依据还需要 PTE offset/watermark 证据。

**Q5: 为什么不能把 FVP allocator 数字当 E84？**  
A: FVP runner 的 allocator 容量和运行环境不同，例如 FVP 日志 `method_allocator_used: 138937 / 62914560` 和 `temp_allocator: 2097152`，见 `fvp_e84_final_compare.log:89-94`。E84 固件配置 method/temp pool 都是 524288，见 `rtconfig.h:410-411`。两者只共享 PTE/模型语义，不能共享“真板内存实测”结论。
