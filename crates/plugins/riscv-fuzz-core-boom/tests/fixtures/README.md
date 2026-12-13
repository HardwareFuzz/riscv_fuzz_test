`csr_trap_normal_terminal.log` retains exact lines 4509 and 4531–4534 from
`artifacts/replay-boom-case002-sc-fixed-20260903-v1/pass_000/boom/rocket_stderr.log`.
Other-hart rows between these lines were omitted. The same hart commits an ECALL
with `trap=0`, then enters the generated trap handler, which reads back the exact
fault PC in `mepc` and synchronous cause 11 in `mcause`. The regression checks a
contradiction in recorded evidence; it never infers exception behavior from the
ECALL opcode alone.
