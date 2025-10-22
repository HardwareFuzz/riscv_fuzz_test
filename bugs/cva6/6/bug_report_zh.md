# CVA6 缺陷报告 · PMP CSR 探测后，`sb x3, 0(x2)` 紧跟 `hlvx.hu x20, 0(x2)` 被误判为 `LD_ACCESS_FAULT`

## 摘要
- **相关组件：** CVA6 处理器核（RV64，M 态）。
- **触发条件：** 先连续读取 `mseccfg`、`pmpcfg*`、`pmpaddr*` 等 CSR，随后执行 `sb x3, 0(x2)`，并紧接一条 `hlvx.hu x20, 0(x2)`。
- **异常现象：** CVA6 对该 store 和随后的 hypervisor 向量加载均报告 `LD_ACCESS_FAULT`，虽然目标地址位于用户内存窗口内部；Spike 与 Rocket 均能顺利完成该指令对。
- **回归范围：** 只要去掉 CSR 探测或去掉紧随其后的 `hlvx.hu`，CVA6 的 `sb` 都能正常执行；同时具备两项条件时才触发异常。

## 纵向对比 · 不同验证脚本的表现

| 场景 | 指令骨架 | CVA6 结果 | 说明 |
|------|----------|-----------|------|
| `verify_1` | `li x2, 0x8fffffdc` → `li x3, 0` → **`sb x3, 0(x2)`** | Store 正常，无异常 | 基准场景，无 hypervisor load，无 CSR 流水。 |
| `verify_2` | `li x2, …` → `li x3, 0` → **`sb x3, 0(x2)`** → `hlvx.hu x20, 0(x2)` | Store 正常；仅 `hlvx.hu` 触发 `LD_ACCESS_FAULT` | 表明该地址上的 `hlvx.hu` 有问题，但 store 结果仍然正确。 |
| `verify_3` | `csrr x19, mseccfg/pmpcfg*/pmpaddr*` × 11 → `li` 设置 → **`sb x3, 0(x2)`** → `hlvx.hu x20, 0(x2)` | `sb` 与 `hlvx.hu` 均报告 `LD_ACCESS_FAULT` | 唯一使 store 失败的组合，要求既有 CSR 探测，又有紧随的 `hlvx.hu`。 |

`verify_2` 与 `verify_3` 的唯一区别就是前置的 PMP 相关 CSR 访问，因此可以确定：CSR 探测与 `sb`→`hlvx.hu` 指令对的组合触发了错误。

## 横向对比 · 失败序列在不同内核上的差异

**测试指令序列（`verify_3/input.S`）：**

```assembly
csrr x19, mseccfg
csrr x19, pmpcfg0
csrr x19, pmpcfg2
csrr x19, pmpaddr0
csrr x19, pmpaddr1
csrr x19, pmpaddr2
csrr x19, pmpaddr3
csrr x19, pmpaddr4
csrr x19, pmpaddr5
csrr x19, pmpaddr6
csrr x19, pmpaddr7
li   x2, 0x8fffffdc
li   x3, 0x0
sb   x3, 0(x2)
hlvx.hu x20, 0(x2)
```

| 内核 | `sb x3, 0(x2)` 结果 | `hlvx.hu x20, 0(x2)` 结果 | 备注 |
|------|---------------------|---------------------------|------|
| **CVA6** | 抛出 `LD_ACCESS_FAULT`（异常序号 13） | 抛出 `LD_ACCESS_FAULT` | store 的异常类型被误标为 load 故障。 |
| **Rocket** | 正常写入：`mem([0x8fffffdc] → 0x00)` | 抛出 `mcause = 0x5（LOAD_ACCESS_FAULT）` | 与 `verify_2` 一致，仅 `hlvx.hu` 出错。 |
| **Spike** | 正常写入：`mem([0x8fffffdc] → 0x00)` | 正常加载：`x20 ← 0x0` | 参考实现，无异常。 |

三者的用户内存窗口均为 `0x0000000080002000 – 0x000000008fffffff`，目标地址始终位于允许范围内。

## 预期与实际行为
- **预期行为（以 Spike / Rocket 的 store 结果为准）：** `sb` 应无异常地把 `0x8fffffdc` 写成 0，若有陷入，应由随后的 `hlvx.hu` 引发并标记为 `LOAD_ACCESS_FAULT`。
- **实际行为（CVA6）：** `sb` 被阻断且异常原因被错误归类为 load 访问故障；随后的 `hlvx.hu` 也继承了同样的故障，内存数据未被更新，软件接收到意料之外的 store 异常。

## 影响评估
- 探测 PMP CSR 后，在用户窗口上边界执行紧凑的 store/load 序列会在 CVA6 上失败，却在参考实现上成功，导致跨平台兼容性问题。
- 异常类型错误，妨碍软件的异常处理逻辑，掩盖真实问题。
- 目标字节未被写入，造成可观察的架构行为偏差。

## 可能原因
- 起始的 `csrr x19, mseccfg` 在 CVA6 上触发 `ILLEGAL_INSTR`，可能使异常流水线遗留状态，后续 store 在 `hlvx.hu` 发射时被错误重放或重分类。
- PMP 权限缓存可能在遇到前序故障后被污染，导致紧随的 store 被误判为不可写，尤其是在有 hypervisor load 紧跟的情况下。
- `hlvx.hu` 访问可能复用了前一条 store 的访存元数据，使异常原因被交叉污染。

## 建议后续动作
1. 在带 CSR 历史的仿真中跟踪 `sb`/`hlvx.hu` 指令对的访存流水，确认 hypervisor load 的发射是否改变了 store 的许可或异常原因。
2. 检查异常标签逻辑，确保 store 请求不会被归类为 load 类型的故障。
3. 将上述三个场景制作为自动回归，明确验证 `sb` 必须无异常完成，并单独检查 `hlvx.hu` 的异常结果。
