SECTIONS
{
    . = 0x00000000;
    .text : {
        *(.text)
    }
    .data : {
        *(.data)
        *(.data.*)
    }
    .bss : {
        *(.bss)
        *(.bss.*)
    }
    .tohost : {
        *(.tohost)
    }
}