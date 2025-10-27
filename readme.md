## 依赖
需要自行构建和安装riscv gnu toolchain(new lib, multilib), riscv isa sim(即spike), cva6(需要动态链接库，因此需要自行构建, https://github.com/HardwareFuzz/cva6 下有build.sh，构建后移动build_result内的bin来覆盖riscv_impls_bins即可)

## 运行

### 构建

```rust
cargo build --release
```

### 运行

查看下面的帮助信息
```rust
cargo run --release -- help
```