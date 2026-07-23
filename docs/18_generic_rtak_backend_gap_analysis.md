# TinyCNN RT-AK ExecuTorch Backend 通用化差距分析

本文只分析当前 TinyCNN/E84 集成距离通用 RT-AK ExecuTorch Backend 的差距，不声称当前已经是通用生产级 Backend，也不做源码修改。

## 当前公开接口事实

仓库事实：

- C API 只有 `rt_ai_executorch_config_t { model_name, pte_data, pte_size }` 和 `init/get_input/run/get_output/deinit`，见 `C:\tinycnn\tinycnn-executorch\rtak_plugin_executorch\backend_executorch\include\rt_ai_executorch_backend.h:17-28`。
- `config == 0` 时默认解析到 embedded TinyCNN PTE，`backend.c:63-71`。
- runtime 是单例 `RuntimeContext g_ctx`，`runtime.cpp:177`。
- runtime 固定选择 Program 第 0 个 method，`runtime.cpp:577-590`。
- C API 只返回一个 input pointer 和一个 output pointer，`runtime.cpp:680-726`。

结论：当前是“TinyCNN + embedded PTE + E84/PSoC U55 + 单例 runtime”的可运行集成，不是通用生产级 RT-AK ExecuTorch Backend。

## 硬编码清单

| 类别 | 当前硬编码 | 证据 | 影响 |
| --- | --- | --- | --- |
| TinyCNN 模型名 | 默认 `model_name = "tinycnn"` | `backend.c:63-66` | 多模型默认加载不可用，需要显式 config 且上层没有模型注册表 |
| embedded PTE | 默认 `rt_ai_tinycnn_model_data`/len | `backend.c:69-71`; generated header `rt_ai_tinycnn_model_data.h:10-11` | PTE 来源固定到 C array |
| PTE artifact 校验 | size `31696`、FNV `0xDC0BDB6E` | `backend.c:87-88`; check at `backend.c:498-516` | 校验逻辑绑定 TinyCNN 单一产物 |
| build 模型路径 | `examples/tinycnn/generated/embedded/models/tinycnn` | app `SConscript:20-37` | 构建脚本不是模型无关 |
| embedded-only app | 非 embedded PTE 直接 raise | app `SConscript:60-65` | Kconfig 虽有 QSPI 选项，当前 app 不支持外部 Flash PTE |
| 固定 WSL workspace | default `//wsl$/Ubuntu-22.04/home/zwb/work/ethosu_tinycnn` | app `SConscript:78-84` | 构建环境不可移植 |
| 固定库集合 | `libexecutorch.a`, `libexecutorch_core.a`, Ethos-U delegate, kernels, core driver 等 | app `SConscript:97-108`, `:144-152` | backend 构建与当前 ExecuTorch build layout 强绑定 |
| 固定 method | `get_method_name(0)` | `runtime.cpp:577-590` | 无法选择 method name/id；多 method PTE 不完整 |
| pool 上限 | method/temp 512 KiB，planned max 8，IO max 4 | `rtconfig.h:410-413`; runtime default `runtime.cpp:30-43` | 内存策略编译期固定；无 per-model pool |
| static pools | `g_method_pool`, `g_temp_pool` | `runtime.cpp:69-72`; nm 显示两个 512 KiB | 多实例不可共享/隔离 |
| 单例 runtime | `RuntimeContext g_ctx` | `runtime.cpp:177` | 不支持并发多模型、多实例、线程安全 |
| 单 input/output API | `get_input()`/`get_output()` 只返回 cached input0/output0 | `runtime.cpp:680-726` | 多 IO 上层无法访问 |
| 内部 IO 上限但只用 0 | `input_evalues[4]`、`output_evalues[4]`，但 bind 只缓存 index 0 | `runtime.cpp:135-136`, `:261-268`, `:443-450` | 内部部分支持 count 检查，不等于通用 IO API |
| TinyCNN 输入填充 | `fill_input0_with_ones()` | `runtime.cpp:319-324`; demo 调用 `backend.c:269` | 不是通用 SetInput |
| TinyCNN 输出解释 | `tinycnn_output_top1_float4()` | `backend.c:191-213`; demo 使用 `backend.c:310` | 输出假设 float4，INT8/多输出不通用 |
| dump output 固定 output0 | `dump_output0(max_elems)` | `runtime.cpp:378-383`; C wrapper `runtime.cpp:729-730` | 调试接口不支持多输出 |
| PSoC/E84 平台绑定 | `mxu55_interrupt_npu_IRQn`, `U550_BASE`, PDL `Cy_*` | `psoc.c:361-383` | 不可直接移植到其他 RT-Thread U55 板 |
| 单 driver/IRQ state | `g_executorch_ethosu_driver`, `g_executorch_ethosu_irq_cfg`, initialized flag | `psoc.c:65-68` | 不支持多 U55 device 或多 runtime instance |
| cache policy 固定宏 | range cache、line size、timeout、priority | `rtconfig.h:414-417`; `psoc.c:19-32`, `:215-337` | 缺 per-platform/per-memory-region 策略 |

## 能力矩阵

| 能力 | 当前支持情况 | 证据 | 判断 |
| --- | --- | --- | --- |
| 单 TinyCNN embedded PTE | 支持 | 真板日志 `e84_first_inference_serial.log:1-26`; PTE config `backend.c:63-71` | 仓库事实 |
| 多模型顺序加载 | 部分可能，但未证明 | API 可传 `pte_data/pte_size`，`backend.h:17-22`; runtime `g_ctx.reset()`，`runtime.cpp:536` | 工程推断。缺模型注册、hash策略、重复 init/deinit stress |
| 多模型并发 | 不支持 | `g_ctx` 单例 `runtime.cpp:177`; platform static driver `psoc.c:65-68` | 仓库事实 |
| 多实例 | 不支持 | static pools and singleton context | 仓库事实 |
| 多输入/多输出 | 内部 count 上限 4，但公开 API 不支持 | `runtime.cpp:237-278`, `:426-460`, `:680-726` | 部分内部能力，不是通用接口 |
| INT8 IO | 无通用 IO metadata API | 当前 demo top1 float4 `backend.c:191-213`; input fill fixed `runtime.cpp:319-324` | 尚未证明通用支持 |
| 外部 Flash/QSPI PTE | Kconfig 有选项，但 app 拒绝 | Kconfig `backend_executorch\Kconfig:15-17`; app `SConscript:60-65`; `backend.c:486-487` 提示 qspi 需外部传入 | 未实现可用产品路径 |
| 线程安全 | 不支持 | 无 `g_ctx` 锁；driver reserve 只序列化 U55 driver，`ethosu_driver.c:747-752` | 仓库事实 |
| 重复 init/deinit | demo loop 会重复调用，但无 stress 结论 | `backend.c:394`; runtime deinit `runtime.cpp:733-738` | 尚未证明健壮 |
| 错误恢复 | 有局部 reset/soft reset 路径 | runtime reset `runtime.cpp:529-536`; platform deinit soft reset `psoc.c:410-416`; driver timeout reset `ethosu_driver.c:578-608` | 代码路径存在，缺故障注入验证 |
| 平台抽象 | weak init/deinit + driver hook，但无完整 ops table | runtime weak hooks `runtime.cpp:25-28`; PSoC implementation `psoc.c:348-418` | 初步抽象，不是通用平台层 |

## 通用化最小接口设计

目标：在不破坏当前 TinyCNN demo 的前提下，把“模型实例、IO、内存、平台”显式化。

```c
typedef struct rtak_et_model_desc
{
    const char *name;
    const void *pte_data;
    size_t pte_size;
    const char *method_name;          /* NULL means first method only during transition */
    uint32_t expected_fnv1a32;        /* 0 means skip */
    uint32_t flags;                   /* embedded, mmap, external_flash */
} rtak_et_model_desc_t;

typedef struct rtak_et_pool_desc
{
    void *method_pool;
    size_t method_pool_size;
    void *temp_pool;
    size_t temp_pool_size;
} rtak_et_pool_desc_t;

typedef struct rtak_et_io_desc
{
    uint32_t index;
    const char *name;
    uint32_t dtype;
    const int32_t *dims;
    size_t num_dims;
    size_t nbytes;
    void *data;
    float scale;
    int32_t zero_point;
} rtak_et_io_desc_t;

typedef struct rtak_et_backend rtak_et_backend_t;

int rtak_et_open(const rtak_et_model_desc_t *model,
                 const rtak_et_pool_desc_t *pools,
                 rtak_et_backend_t **out);
int rtak_et_close(rtak_et_backend_t *ctx);
int rtak_et_get_io_count(rtak_et_backend_t *ctx, size_t *n_in, size_t *n_out);
int rtak_et_get_input_desc(rtak_et_backend_t *ctx, size_t index, rtak_et_io_desc_t *out);
int rtak_et_get_output_desc(rtak_et_backend_t *ctx, size_t index, rtak_et_io_desc_t *out);
int rtak_et_set_input(rtak_et_backend_t *ctx, size_t index, const void *data, size_t nbytes);
int rtak_et_run(rtak_et_backend_t *ctx);
int rtak_et_get_stats(rtak_et_backend_t *ctx, void *stats, size_t stats_size);
```

最小策略：

- 初期仍可默认创建一个静态 `rtak_et_backend_t`，但接口层不要暴露 `g_ctx`。
- `method_name == NULL` 时保留当前 `get_method_name(0)` 行为，但文档标记为兼容路径。
- pool 可先传 NULL 使用默认静态 pool，后续允许 per-model/per-instance pool。
- IO desc 必须返回 dtype、dims、nbytes 和 quant 参数，否则 INT8/多 IO 无法通用。

## 目录重构建议

建议结构：

```text
rtak_plugin_executorch/
  backend_executorch/
    include/
      rtak_executorch_backend.h
      rtak_executorch_platform.h
    src/
      runtime_context.cpp
      model_loader.cpp
      io_binding.cpp
      memory_planner.cpp
      error_map.cpp
    ports/
      psoc_e84_ethosu/
        ethosu_platform_psoc.c
        platform_config.h
    demos/
      tinycnn/
        tinycnn_msh.c
        tinycnn_artifact_check.c
        generated/
```

拆分原则：

- backend core 不 include `rt_ai_tinycnn_model_data.h`。
- TinyCNN top1、fill ones、artifact hash 放到 demo 层。
- PSoC `Cy_*`、`U550_BASE`、`mxu55_interrupt_npu_IRQn` 放到 `ports/psoc_e84_ethosu`。
- memory pool 和 cache policy 通过 descriptor/options 注入，不在 runtime core 写死。

## 分阶段改造顺序

1. 冻结现状证据：保留当前 TinyCNN 命令和日志格式，新增只读统计文档和可选 instrumentation 宏。
2. 分离 TinyCNN demo：把 `tinycnn_run`, `tinycnn_artifact_check`, `fill ones`, `top1_float4` 从 backend core 中移出。
3. 引入 `rtak_et_model_desc_t`：支持显式 model name、PTE pointer/size、method name、hash；默认 TinyCNN 作为 demo adapter。
4. 引入 IO metadata API：支持多 input/output、dtype、shape、quant 参数；保留旧 `get_input/get_output` 作为 input0/output0 兼容 API。
5. 引入 pool descriptor 和 watermark：method/temp pool 可配置，输出 actual peak used，先基于 TinyCNN 缩小 pool，再验证 100/1000 次。
6. 外部 Flash PTE：实现 mmap/QSPI DataLoader 或 external segment loader，补齐 alignment/cache/hash/生命周期策略。
7. 平台 ops 抽象：IRQ 注册、cache clean/invalidate、timer/cycle counter、Ethos-U base/IRQ、semaphore/mutex 均由 port 提供。
8. 线程安全和多实例：把 `g_ctx` 改为 handle；对 shared U55 driver 使用明确锁；定义并发策略为 reject/serialize/multi-device。
9. 错误恢复：timeout、IRQ 丢失、delegate error、allocator OOM、重复 init/deinit 用故障注入和真板日志验证。

## 尚未证明清单

- 多模型和多实例在 E84 真板可稳定运行。
- 外部 Flash/QSPI PTE 在当前 linker/cache/driver 组合下可直接执行。
- INT8 input/output 的通用 set/get 和 quant 参数正确。
- pool 缩小后的最小安全值。
- 线程安全和错误恢复。
- 平台抽象能覆盖非 PSoC E84 的 RT-Thread U55 板。

## 高价值面试追问答案

**Q1: 当前为什么不能称为通用 Backend？**  
A: 因为模型选择、构建路径、PTE 校验、method 选择、IO API、pool、平台 IRQ/base 都有硬编码。典型证据包括默认 `model_name="tinycnn"` 和 embedded PTE，`backend.c:63-71`；固定第 0 个 method，`runtime.cpp:584`；单例 `g_ctx`，`runtime.cpp:177`；PSoC U55 IRQ/base，`psoc.c:361-383`。

**Q2: 多输入多输出离当前实现差多远？**  
A: runtime 内部已经有 `input_evalues[RT_AI_EXECUTORCH_MAX_IO_TENSORS]` 和 output 数组，`runtime.cpp:135-136`，并检查 input/output count，`runtime.cpp:237-240`, `:426-429`。但公开 API 只返回 input0/output0，`runtime.cpp:680-726`；fill/dump 也只处理 0 号 tensor。所以需要新增 IO desc 和 index-based set/get。

**Q3: 外部 Flash PTE 为什么不是打开 Kconfig 就行？**  
A: Kconfig 有 `RT_AI_EXECUTORCH_LOAD_QSPI`，见 `backend_executorch\Kconfig:15-17`，但 E84 app `SConscript:60-65` 非 embedded 直接 raise。C 代码在 artifact check 中也提示 qspi mode 必须通过 `rt_ai_executorch_init()` 传入 mapped PTE，`backend.c:486-487`。还缺外部 flash mapping、alignment、cache、hash、生命周期和错误恢复证据。

**Q4: 多实例最小改造是什么？**  
A: 先把 `RuntimeContext g_ctx` 变成 handle 持有的 context，把 method/temp pool 从 static global 变成 `pool_desc` 注入；再把 PSoC driver 单例明确为 platform shared resource，用 driver-level lock 或返回 busy。否则两个 instance 会共享 `g_ctx`、static pools 和同一个 `g_executorch_ethosu_driver`。

**Q5: 错误恢复目前有哪些代码路径，缺什么证明？**  
A: runtime init 失败会 `g_ctx.reset()` 并 platform deinit，见 `runtime.cpp:529-536`；platform deinit 会 disable IRQ、soft reset、`ethosu_deinit()`，见 `psoc.c:410-416`；core driver wait timeout/error 会 invalidate cache、调用 end callback、release power，并 soft reset，见 `ethosu_driver.c:578-608`。缺的是真板故障注入日志，例如强制 timeout、OOM、IRQ 丢失、重复 init/deinit 1000 次。
