# RISCSmith (`riscv-fuzz-test`)

[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)

**RISCSmith** 是面向 RISC-V 处理器核心的指令构造、动态差分测试与在线缺陷归约框架（发表于 **DAC 2026**），底层指令模型由 [`riscv-instruction-crates`](https://github.com/HardwareFuzz/riscv-instruction-crates) 提供。

> 主分支仅保留核心 CLI、差分与归约引擎及核插件；Web 可视化前后端与 Docker 打包环境维护在 `web-docker` 分支。

## 核心能力与目录结构

- **`crates/riscv-fuzz-cli/`**（二进制 `riscv_fuzz_test`）：命令行主入口，支持 `diff`、`diff-spike`、`replay`、`generate`、`render-timeline` 与插件诊断命令。
- **`crates/riscv-fuzz-diff/` & `crates/riscv-fuzz-testcase-engine/`**：约束随机用例生成、单核/多核执行、异常与写差异定位及自动化归约引擎。
- **`crates/plugins/riscv-fuzz-core-*`**：动态共享库插件，内置 Spike、Rocket、BOOM、CVA6、Ibex、Kronos、OpenC906、OpenC910、PicoRV32、VexRiscv、XiangShan 等核适配器。
- **`configs/`**：正式实验模板（`configs/experiments/`）与按 section 替换的覆盖配置（`configs/overlays/`）。

## 环境准备

运行前请确保本机已安装：

- **Rust 工具链**（Edition 2024）与 **Python 3**
- **RISC-V GNU Toolchain**（`riscv64-unknown-elf-gcc` / `as` / `ld` / `objdump`）与 **Spike**（`spike`）
- 目标 RTL/仿真器执行包装二进制（动态插件只负责协议适配与日志解析，运行 `plugin doctor` 可直接查看缺失的环境变量）

## 快速开始

### 1. 构建并检查插件环境

```bash
# 构建 CLI 与全部核插件，并将共享库收集到 riscv_fuzz_plugins/
./scripts/build_plugin_bundle.sh --release
export RISCV_FUZZ_PLUGIN_DIRS="$PWD/riscv_fuzz_plugins"

# 检查插件装载状态与外部 core provider 环境变量
cargo run -p riscv_fuzz_test --release -- plugin doctor --format markdown
```

### 2. 运行差分测试

**以 Spike 为参考核心进行差分测试（`diff-spike`）：**

```bash
cargo run -p riscv_fuzz_test --release -- diff-spike \
  --config configs/experiments/rv64_diff_spike.toml \
  --core rocket \
  --max-cases 1 \
  --max-reduction-rounds 3 \
  --seed 0 \
  --run-dir artifacts/spike_rocket
```

**多核差分测试（`diff`，支持通过 `--overlay` 组合核心与报告配置）：**

```bash
cargo run -p riscv_fuzz_test --release -- diff \
  --config configs/experiments/rv64_diff.toml \
  --overlay configs/overlays/reporting_emit_full.toml,configs/overlays/cores_spike_rocket_single.toml \
  --run-dir artifacts/manual_diff
```

### 3. 常用子命令

| 命令 | 说明 |
| --- | --- |
| `plugin catalog` / `plugin doctor` | 列出已装载插件能力 / 诊断插件与运行环境 |
| `diff` | 在兼容核心集合上生成用例并执行差分与归约 |
| `diff-spike` | 以 Spike 为固定参考，对目标核心执行差分分析 |
| `replay` | 基于已有 `testcase.json` 重放差分流程 |
| `generate` | 仅生成汇编、ELF 与 `testcase.json` 等输入工件 |
| `render-timeline` | 根据 `execution_output.json` 离线渲染执行时间线 SVG |

更多参数可通过 `cargo run -p riscv_fuzz_test --release -- <subcommand> --help` 查看。

## 学术引用

如果你在学术研究中使用了本项目，请引用我们的 **DAC 2026** 论文（完整引用元数据见 [`CITATION.cff`](CITATION.cff)）：

```bibtex
@inproceedings{zhang2026riscsmith,
  title     = {RISCSmith: Finding RISC-V CPU Bugs via Rich Instruction Construction and On-the-fly Differential Analysis},
  author    = {Zhang, Xudong and Chen, Yuanliang and Yu, Zehong and Yan, Zhen and Ma, Fuchen and Shi, Dalong and Jiang, Yu},
  booktitle = {Proceedings of the 63rd ACM/IEEE Design Automation Conference (DAC '26)},
  pages     = {1--7},
  year      = {2026},
  month     = jul,
  doi       = {10.1145/3770743.3803916},
  url       = {https://dl.acm.org/doi/10.1145/3770743.3803916}
}
```

## 开源协议

本项目采用 **[GNU Affero General Public License v3.0 only (AGPL-3.0-only)](LICENSE)** 开源，版权信息见 [`NOTICE`](NOTICE)。如需商业闭源授权，请联系作者团队。
