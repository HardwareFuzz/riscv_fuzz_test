#!/usr/bin/env fish

# RISC-V Wrapper Environment Setup Script for Fish Shell
# Source this script to set up required environment variables

# Get the absolute directory where this script is located
set -l SCRIPT_DIR (path dirname (path resolve (status --current-filename)))
# Keep helper binaries exported in current shell and persisted for future Fish sessions
function __set_riscv_wrapper --argument-names name value
    set -gx $name $value
    set -Ux $name $value
end

# Set RISC-V wrapper binary paths - permanently in Fish config and export to subprocesses
__set_riscv_wrapper RISCV_WRAPPER_CVA6_RV32_BIN "$SCRIPT_DIR/riscv_impls_bins/cva6_rv32"
__set_riscv_wrapper RISCV_WRAPPER_CVA6_RV64_BIN "$SCRIPT_DIR/riscv_impls_bins/cva6_rv64"
__set_riscv_wrapper RISCV_WRAPPER_PICORV32_BIN "$SCRIPT_DIR/riscv_impls_bins/picorv32"
__set_riscv_wrapper RISCV_WRAPPER_ROCKET_RV32_BIN "$SCRIPT_DIR/riscv_impls_bins/rocket_rv32"
__set_riscv_wrapper RISCV_WRAPPER_ROCKET_RV64_BIN "$SCRIPT_DIR/riscv_impls_bins/rocket_rv64"
__set_riscv_wrapper RISCV_WRAPPER_SPIKE_BIN "$SCRIPT_DIR/spike"

# Verify binaries exist (except spike which is expected to be in PATH)
echo "RISC-V environment variables set:"
echo "  RISCV_WRAPPER_CVA6_RV32_BIN=$RISCV_WRAPPER_CVA6_RV32_BIN"
echo "  RISCV_WRAPPER_CVA6_RV64_BIN=$RISCV_WRAPPER_CVA6_RV64_BIN"
echo "  RISCV_WRAPPER_PICORV32_BIN=$RISCV_WRAPPER_PICORV32_BIN"
echo "  RISCV_WRAPPER_ROCKET_RV32_BIN=$RISCV_WRAPPER_ROCKET_RV32_BIN"
echo "  RISCV_WRAPPER_ROCKET_RV64_BIN=$RISCV_WRAPPER_ROCKET_RV64_BIN"
echo "  RISCV_WRAPPER_SPIKE_BIN=$RISCV_WRAPPER_SPIKE_BIN"

# Check if local binaries exist
for bin in $RISCV_WRAPPER_CVA6_RV32_BIN $RISCV_WRAPPER_CVA6_RV64_BIN $RISCV_WRAPPER_PICORV32_BIN $RISCV_WRAPPER_ROCKET_RV32_BIN $RISCV_WRAPPER_ROCKET_RV64_BIN
    if not test -f "$bin"
        echo "Warning: $bin does not exist"
    end
end

# Check if spike is available in PATH
if not command -v spike >/dev/null 2>&1
    echo "Warning: 'spike' command not found in PATH"
end

echo "Environment setup complete!"
