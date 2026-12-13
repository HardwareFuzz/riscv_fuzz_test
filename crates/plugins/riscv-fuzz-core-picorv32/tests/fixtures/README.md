`irq_exception_normal_terminal.log` retains exact lines 1862, 1872 and 1876 from
`artifacts/repeated-dualhart-5cases-fixed-20260903/repeat_2/picorv32_rv32/spike_picorv32_rv32/rv32_case_001_w01_1788429689_378622495/pass_000/picorv32/picorv32_stdout.log`.
The core logs an explicit exception, emits a normal RVFI terminal at the same PC,
then enters its IRQ handler at address 0x10. The legacy trace has no numeric cause
or token; the parser binds the exception only to the next same-hart terminal by
dynamic ordinal, PC and exact instruction bits. Tests also construct the modern
tokenized spelling of the same contradictory terminal; those fields are derived
test inputs, not claimed to be bytes from the old log.
