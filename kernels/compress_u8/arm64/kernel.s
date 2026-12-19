// size_t compress_u8(const uint8_t *x, const bool *mask, uint8_t *out, size_t n);
// x0 = x, x1 = mask (any non-zero byte is True), x2 = out (scratch, n bytes), x3 = n.
//
// Two paths chosen by density:
// - Sparse (64 elements per step, while >= 65 remain): normalize mask bytes
//   with umin #1, pack into a 64-bit word (bit 63-j = byte j). Skip zero
//   blocks without touching x or out; copy <= 6 or <= 12 selected bytes via
//   clz + bic; fall into dense if > 12 are selected.
// - Dense (32 elements per step as four 8-element blocks): normalize mask bytes
//   with umin #1, pack each 8 bytes into an 8-bit index via mul, look up an
//   8-byte tbl permutation (2 KB table in __TEXT,__const), store 8 bytes at
//   out, and advance out by popcount.
.section __TEXT,__const
.p2align 4
Lbit_shifts:
    .byte 0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7

.p2align 4
Lshuffle:
    .byte 0,0,0,0,0,0,0,0  // 0x00
    .byte 0,0,0,0,0,0,0,0  // 0x01
    .byte 1,0,0,0,0,0,0,0  // 0x02
    .byte 0,1,0,0,0,0,0,0  // 0x03
    .byte 2,0,0,0,0,0,0,0  // 0x04
    .byte 0,2,0,0,0,0,0,0  // 0x05
    .byte 1,2,0,0,0,0,0,0  // 0x06
    .byte 0,1,2,0,0,0,0,0  // 0x07
    .byte 3,0,0,0,0,0,0,0  // 0x08
    .byte 0,3,0,0,0,0,0,0  // 0x09
    .byte 1,3,0,0,0,0,0,0  // 0x0a
    .byte 0,1,3,0,0,0,0,0  // 0x0b
    .byte 2,3,0,0,0,0,0,0  // 0x0c
    .byte 0,2,3,0,0,0,0,0  // 0x0d
    .byte 1,2,3,0,0,0,0,0  // 0x0e
    .byte 0,1,2,3,0,0,0,0  // 0x0f
    .byte 4,0,0,0,0,0,0,0  // 0x10
    .byte 0,4,0,0,0,0,0,0  // 0x11
    .byte 1,4,0,0,0,0,0,0  // 0x12
    .byte 0,1,4,0,0,0,0,0  // 0x13
    .byte 2,4,0,0,0,0,0,0  // 0x14
    .byte 0,2,4,0,0,0,0,0  // 0x15
    .byte 1,2,4,0,0,0,0,0  // 0x16
    .byte 0,1,2,4,0,0,0,0  // 0x17
    .byte 3,4,0,0,0,0,0,0  // 0x18
    .byte 0,3,4,0,0,0,0,0  // 0x19
    .byte 1,3,4,0,0,0,0,0  // 0x1a
    .byte 0,1,3,4,0,0,0,0  // 0x1b
    .byte 2,3,4,0,0,0,0,0  // 0x1c
    .byte 0,2,3,4,0,0,0,0  // 0x1d
    .byte 1,2,3,4,0,0,0,0  // 0x1e
    .byte 0,1,2,3,4,0,0,0  // 0x1f
    .byte 5,0,0,0,0,0,0,0  // 0x20
    .byte 0,5,0,0,0,0,0,0  // 0x21
    .byte 1,5,0,0,0,0,0,0  // 0x22
    .byte 0,1,5,0,0,0,0,0  // 0x23
    .byte 2,5,0,0,0,0,0,0  // 0x24
    .byte 0,2,5,0,0,0,0,0  // 0x25
    .byte 1,2,5,0,0,0,0,0  // 0x26
    .byte 0,1,2,5,0,0,0,0  // 0x27
    .byte 3,5,0,0,0,0,0,0  // 0x28
    .byte 0,3,5,0,0,0,0,0  // 0x29
    .byte 1,3,5,0,0,0,0,0  // 0x2a
    .byte 0,1,3,5,0,0,0,0  // 0x2b
    .byte 2,3,5,0,0,0,0,0  // 0x2c
    .byte 0,2,3,5,0,0,0,0  // 0x2d
    .byte 1,2,3,5,0,0,0,0  // 0x2e
    .byte 0,1,2,3,5,0,0,0  // 0x2f
    .byte 4,5,0,0,0,0,0,0  // 0x30
    .byte 0,4,5,0,0,0,0,0  // 0x31
    .byte 1,4,5,0,0,0,0,0  // 0x32
    .byte 0,1,4,5,0,0,0,0  // 0x33
    .byte 2,4,5,0,0,0,0,0  // 0x34
    .byte 0,2,4,5,0,0,0,0  // 0x35
    .byte 1,2,4,5,0,0,0,0  // 0x36
    .byte 0,1,2,4,5,0,0,0  // 0x37
    .byte 3,4,5,0,0,0,0,0  // 0x38
    .byte 0,3,4,5,0,0,0,0  // 0x39
    .byte 1,3,4,5,0,0,0,0  // 0x3a
    .byte 0,1,3,4,5,0,0,0  // 0x3b
    .byte 2,3,4,5,0,0,0,0  // 0x3c
    .byte 0,2,3,4,5,0,0,0  // 0x3d
    .byte 1,2,3,4,5,0,0,0  // 0x3e
    .byte 0,1,2,3,4,5,0,0  // 0x3f
    .byte 6,0,0,0,0,0,0,0  // 0x40
    .byte 0,6,0,0,0,0,0,0  // 0x41
    .byte 1,6,0,0,0,0,0,0  // 0x42
    .byte 0,1,6,0,0,0,0,0  // 0x43
    .byte 2,6,0,0,0,0,0,0  // 0x44
    .byte 0,2,6,0,0,0,0,0  // 0x45
    .byte 1,2,6,0,0,0,0,0  // 0x46
    .byte 0,1,2,6,0,0,0,0  // 0x47
    .byte 3,6,0,0,0,0,0,0  // 0x48
    .byte 0,3,6,0,0,0,0,0  // 0x49
    .byte 1,3,6,0,0,0,0,0  // 0x4a
    .byte 0,1,3,6,0,0,0,0  // 0x4b
    .byte 2,3,6,0,0,0,0,0  // 0x4c
    .byte 0,2,3,6,0,0,0,0  // 0x4d
    .byte 1,2,3,6,0,0,0,0  // 0x4e
    .byte 0,1,2,3,6,0,0,0  // 0x4f
    .byte 4,6,0,0,0,0,0,0  // 0x50
    .byte 0,4,6,0,0,0,0,0  // 0x51
    .byte 1,4,6,0,0,0,0,0  // 0x52
    .byte 0,1,4,6,0,0,0,0  // 0x53
    .byte 2,4,6,0,0,0,0,0  // 0x54
    .byte 0,2,4,6,0,0,0,0  // 0x55
    .byte 1,2,4,6,0,0,0,0  // 0x56
    .byte 0,1,2,4,6,0,0,0  // 0x57
    .byte 3,4,6,0,0,0,0,0  // 0x58
    .byte 0,3,4,6,0,0,0,0  // 0x59
    .byte 1,3,4,6,0,0,0,0  // 0x5a
    .byte 0,1,3,4,6,0,0,0  // 0x5b
    .byte 2,3,4,6,0,0,0,0  // 0x5c
    .byte 0,2,3,4,6,0,0,0  // 0x5d
    .byte 1,2,3,4,6,0,0,0  // 0x5e
    .byte 0,1,2,3,4,6,0,0  // 0x5f
    .byte 5,6,0,0,0,0,0,0  // 0x60
    .byte 0,5,6,0,0,0,0,0  // 0x61
    .byte 1,5,6,0,0,0,0,0  // 0x62
    .byte 0,1,5,6,0,0,0,0  // 0x63
    .byte 2,5,6,0,0,0,0,0  // 0x64
    .byte 0,2,5,6,0,0,0,0  // 0x65
    .byte 1,2,5,6,0,0,0,0  // 0x66
    .byte 0,1,2,5,6,0,0,0  // 0x67
    .byte 3,5,6,0,0,0,0,0  // 0x68
    .byte 0,3,5,6,0,0,0,0  // 0x69
    .byte 1,3,5,6,0,0,0,0  // 0x6a
    .byte 0,1,3,5,6,0,0,0  // 0x6b
    .byte 2,3,5,6,0,0,0,0  // 0x6c
    .byte 0,2,3,5,6,0,0,0  // 0x6d
    .byte 1,2,3,5,6,0,0,0  // 0x6e
    .byte 0,1,2,3,5,6,0,0  // 0x6f
    .byte 4,5,6,0,0,0,0,0  // 0x70
    .byte 0,4,5,6,0,0,0,0  // 0x71
    .byte 1,4,5,6,0,0,0,0  // 0x72
    .byte 0,1,4,5,6,0,0,0  // 0x73
    .byte 2,4,5,6,0,0,0,0  // 0x74
    .byte 0,2,4,5,6,0,0,0  // 0x75
    .byte 1,2,4,5,6,0,0,0  // 0x76
    .byte 0,1,2,4,5,6,0,0  // 0x77
    .byte 3,4,5,6,0,0,0,0  // 0x78
    .byte 0,3,4,5,6,0,0,0  // 0x79
    .byte 1,3,4,5,6,0,0,0  // 0x7a
    .byte 0,1,3,4,5,6,0,0  // 0x7b
    .byte 2,3,4,5,6,0,0,0  // 0x7c
    .byte 0,2,3,4,5,6,0,0  // 0x7d
    .byte 1,2,3,4,5,6,0,0  // 0x7e
    .byte 0,1,2,3,4,5,6,0  // 0x7f
    .byte 7,0,0,0,0,0,0,0  // 0x80
    .byte 0,7,0,0,0,0,0,0  // 0x81
    .byte 1,7,0,0,0,0,0,0  // 0x82
    .byte 0,1,7,0,0,0,0,0  // 0x83
    .byte 2,7,0,0,0,0,0,0  // 0x84
    .byte 0,2,7,0,0,0,0,0  // 0x85
    .byte 1,2,7,0,0,0,0,0  // 0x86
    .byte 0,1,2,7,0,0,0,0  // 0x87
    .byte 3,7,0,0,0,0,0,0  // 0x88
    .byte 0,3,7,0,0,0,0,0  // 0x89
    .byte 1,3,7,0,0,0,0,0  // 0x8a
    .byte 0,1,3,7,0,0,0,0  // 0x8b
    .byte 2,3,7,0,0,0,0,0  // 0x8c
    .byte 0,2,3,7,0,0,0,0  // 0x8d
    .byte 1,2,3,7,0,0,0,0  // 0x8e
    .byte 0,1,2,3,7,0,0,0  // 0x8f
    .byte 4,7,0,0,0,0,0,0  // 0x90
    .byte 0,4,7,0,0,0,0,0  // 0x91
    .byte 1,4,7,0,0,0,0,0  // 0x92
    .byte 0,1,4,7,0,0,0,0  // 0x93
    .byte 2,4,7,0,0,0,0,0  // 0x94
    .byte 0,2,4,7,0,0,0,0  // 0x95
    .byte 1,2,4,7,0,0,0,0  // 0x96
    .byte 0,1,2,4,7,0,0,0  // 0x97
    .byte 3,4,7,0,0,0,0,0  // 0x98
    .byte 0,3,4,7,0,0,0,0  // 0x99
    .byte 1,3,4,7,0,0,0,0  // 0x9a
    .byte 0,1,3,4,7,0,0,0  // 0x9b
    .byte 2,3,4,7,0,0,0,0  // 0x9c
    .byte 0,2,3,4,7,0,0,0  // 0x9d
    .byte 1,2,3,4,7,0,0,0  // 0x9e
    .byte 0,1,2,3,4,7,0,0  // 0x9f
    .byte 5,7,0,0,0,0,0,0  // 0xa0
    .byte 0,5,7,0,0,0,0,0  // 0xa1
    .byte 1,5,7,0,0,0,0,0  // 0xa2
    .byte 0,1,5,7,0,0,0,0  // 0xa3
    .byte 2,5,7,0,0,0,0,0  // 0xa4
    .byte 0,2,5,7,0,0,0,0  // 0xa5
    .byte 1,2,5,7,0,0,0,0  // 0xa6
    .byte 0,1,2,5,7,0,0,0  // 0xa7
    .byte 3,5,7,0,0,0,0,0  // 0xa8
    .byte 0,3,5,7,0,0,0,0  // 0xa9
    .byte 1,3,5,7,0,0,0,0  // 0xaa
    .byte 0,1,3,5,7,0,0,0  // 0xab
    .byte 2,3,5,7,0,0,0,0  // 0xac
    .byte 0,2,3,5,7,0,0,0  // 0xad
    .byte 1,2,3,5,7,0,0,0  // 0xae
    .byte 0,1,2,3,5,7,0,0  // 0xaf
    .byte 4,5,7,0,0,0,0,0  // 0xb0
    .byte 0,4,5,7,0,0,0,0  // 0xb1
    .byte 1,4,5,7,0,0,0,0  // 0xb2
    .byte 0,1,4,5,7,0,0,0  // 0xb3
    .byte 2,4,5,7,0,0,0,0  // 0xb4
    .byte 0,2,4,5,7,0,0,0  // 0xb5
    .byte 1,2,4,5,7,0,0,0  // 0xb6
    .byte 0,1,2,4,5,7,0,0  // 0xb7
    .byte 3,4,5,7,0,0,0,0  // 0xb8
    .byte 0,3,4,5,7,0,0,0  // 0xb9
    .byte 1,3,4,5,7,0,0,0  // 0xba
    .byte 0,1,3,4,5,7,0,0  // 0xbb
    .byte 2,3,4,5,7,0,0,0  // 0xbc
    .byte 0,2,3,4,5,7,0,0  // 0xbd
    .byte 1,2,3,4,5,7,0,0  // 0xbe
    .byte 0,1,2,3,4,5,7,0  // 0xbf
    .byte 6,7,0,0,0,0,0,0  // 0xc0
    .byte 0,6,7,0,0,0,0,0  // 0xc1
    .byte 1,6,7,0,0,0,0,0  // 0xc2
    .byte 0,1,6,7,0,0,0,0  // 0xc3
    .byte 2,6,7,0,0,0,0,0  // 0xc4
    .byte 0,2,6,7,0,0,0,0  // 0xc5
    .byte 1,2,6,7,0,0,0,0  // 0xc6
    .byte 0,1,2,6,7,0,0,0  // 0xc7
    .byte 3,6,7,0,0,0,0,0  // 0xc8
    .byte 0,3,6,7,0,0,0,0  // 0xc9
    .byte 1,3,6,7,0,0,0,0  // 0xca
    .byte 0,1,3,6,7,0,0,0  // 0xcb
    .byte 2,3,6,7,0,0,0,0  // 0xcc
    .byte 0,2,3,6,7,0,0,0  // 0xcd
    .byte 1,2,3,6,7,0,0,0  // 0xce
    .byte 0,1,2,3,6,7,0,0  // 0xcf
    .byte 4,6,7,0,0,0,0,0  // 0xd0
    .byte 0,4,6,7,0,0,0,0  // 0xd1
    .byte 1,4,6,7,0,0,0,0  // 0xd2
    .byte 0,1,4,6,7,0,0,0  // 0xd3
    .byte 2,4,6,7,0,0,0,0  // 0xd4
    .byte 0,2,4,6,7,0,0,0  // 0xd5
    .byte 1,2,4,6,7,0,0,0  // 0xd6
    .byte 0,1,2,4,6,7,0,0  // 0xd7
    .byte 3,4,6,7,0,0,0,0  // 0xd8
    .byte 0,3,4,6,7,0,0,0  // 0xd9
    .byte 1,3,4,6,7,0,0,0  // 0xda
    .byte 0,1,3,4,6,7,0,0  // 0xdb
    .byte 2,3,4,6,7,0,0,0  // 0xdc
    .byte 0,2,3,4,6,7,0,0  // 0xdd
    .byte 1,2,3,4,6,7,0,0  // 0xde
    .byte 0,1,2,3,4,6,7,0  // 0xdf
    .byte 5,6,7,0,0,0,0,0  // 0xe0
    .byte 0,5,6,7,0,0,0,0  // 0xe1
    .byte 1,5,6,7,0,0,0,0  // 0xe2
    .byte 0,1,5,6,7,0,0,0  // 0xe3
    .byte 2,5,6,7,0,0,0,0  // 0xe4
    .byte 0,2,5,6,7,0,0,0  // 0xe5
    .byte 1,2,5,6,7,0,0,0  // 0xe6
    .byte 0,1,2,5,6,7,0,0  // 0xe7
    .byte 3,5,6,7,0,0,0,0  // 0xe8
    .byte 0,3,5,6,7,0,0,0  // 0xe9
    .byte 1,3,5,6,7,0,0,0  // 0xea
    .byte 0,1,3,5,6,7,0,0  // 0xeb
    .byte 2,3,5,6,7,0,0,0  // 0xec
    .byte 0,2,3,5,6,7,0,0  // 0xed
    .byte 1,2,3,5,6,7,0,0  // 0xee
    .byte 0,1,2,3,5,6,7,0  // 0xef
    .byte 4,5,6,7,0,0,0,0  // 0xf0
    .byte 0,4,5,6,7,0,0,0  // 0xf1
    .byte 1,4,5,6,7,0,0,0  // 0xf2
    .byte 0,1,4,5,6,7,0,0  // 0xf3
    .byte 2,4,5,6,7,0,0,0  // 0xf4
    .byte 0,2,4,5,6,7,0,0  // 0xf5
    .byte 1,2,4,5,6,7,0,0  // 0xf6
    .byte 0,1,2,4,5,6,7,0  // 0xf7
    .byte 3,4,5,6,7,0,0,0  // 0xf8
    .byte 0,3,4,5,6,7,0,0  // 0xf9
    .byte 1,3,4,5,6,7,0,0  // 0xfa
    .byte 0,1,3,4,5,6,7,0  // 0xfb
    .byte 2,3,4,5,6,7,0,0  // 0xfc
    .byte 0,2,3,4,5,6,7,0  // 0xfd
    .byte 1,2,3,4,5,6,7,0  // 0xfe
    .byte 0,1,2,3,4,5,6,7  // 0xff

.text
.globl _compress_u8
.p2align 2
_compress_u8:
    mov     x5, x2                      // x5 = write pointer
    cmp     x3, #64
    b.lo    Ltail_setup
    movi    v17.16b, #1
    adrp    x12, Lbit_shifts@PAGE
    ldr     q19, [x12, Lbit_shifts@PAGEOFF]
    adrp    x9, Lshuffle@PAGE
    add     x9, x9, Lshuffle@PAGEOFF
    add     x4, x1, x3
    sub     x4, x4, #65                 // last mask position a sparse step can start at
    add     x16, x1, x3                 // end of mask
    mov     x3, #0x8000000000000000
    mov     x10, #0x4080
    movk    x10, #0x1020, lsl #16
    movk    x10, #0x0408, lsl #32
    movk    x10, #0x0102, lsl #48
    mov     x11, #0x0101010101010101
    cmp     x1, x4
    b.hi    Lrest                       // exactly 64 elements

Lsparse:                                // at least 65 elements left
    ldp     q0, q1, [x1]
    ldp     q2, q3, [x1, #32]
    umin    v0.16b, v0.16b, v17.16b
    umin    v1.16b, v1.16b, v17.16b
    umin    v2.16b, v2.16b, v17.16b
    umin    v3.16b, v3.16b, v17.16b
    ushl    v0.16b, v0.16b, v19.16b
    ushl    v1.16b, v1.16b, v19.16b
    ushl    v2.16b, v2.16b, v19.16b
    ushl    v3.16b, v3.16b, v19.16b
    addp    v0.16b, v0.16b, v1.16b
    addp    v2.16b, v2.16b, v3.16b
    addp    v0.16b, v0.16b, v2.16b
    addp    v0.16b, v0.16b, v0.16b
    cnt     v1.8b, v0.8b
    fmov    x6, d0
    addv    b1, v1.8b
    rbit    x6, x6
    fmov    w7, s1
    cbz     w7, Lsparse_next
    cmp     w7, #6
    b.hi    Lsparse_more
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #0]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #1]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #2]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #3]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #4]
    clz     x8, x6
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #5]
    add     x5, x5, x7
Lsparse_next:
    add     x0, x0, #64
    add     x1, x1, #64
    cmp     x1, x4
    b.ls    Lsparse
    b       Lrest

Lsparse_more:
    cmp     w7, #12
    b.hi    Ldense_enter
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #0]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #1]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #2]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #3]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #4]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #5]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #6]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #7]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #8]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #9]
    clz     x8, x6
    lsr     x12, x3, x8
    bic     x6, x6, x12
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #10]
    clz     x8, x6
    ldrb    w13, [x0, x8]
    strb    w13, [x5, #11]
    add     x5, x5, x7
    b       Lsparse_next

Ldense_enter:
    mov     x14, #2                     // run 2 * 32 = 64 elements initially
Ldense:
    add     x17, x5, x14, lsl #2        // threshold = out + 4 * x14 (1/8 density)
Ldense_loop:
    ldp     q4, q5, [x1], #32
    ldp     q0, q1, [x0], #32
    umin    v4.16b, v4.16b, v17.16b
    umin    v5.16b, v5.16b, v17.16b
    ext     v6.16b, v0.16b, v0.16b, #8  // bytes 8..15 of x
    ext     v7.16b, v1.16b, v1.16b, #8  // bytes 24..31 of x

    fmov    x6, d4
    mul     x7, x6, x10
    mul     x8, x6, x11
    lsr     x7, x7, #56
    ldr     d2, [x9, x7, lsl #3]
    tbl     v2.8b, {v0.16b}, v2.8b
    str     d2, [x5]
    add     x5, x5, x8, lsr #56

    mov     x6, v4.d[1]
    mul     x7, x6, x10
    mul     x8, x6, x11
    lsr     x7, x7, #56
    ldr     d2, [x9, x7, lsl #3]
    tbl     v2.8b, {v6.16b}, v2.8b
    str     d2, [x5]
    add     x5, x5, x8, lsr #56

    fmov    x6, d5
    mul     x7, x6, x10
    mul     x8, x6, x11
    lsr     x7, x7, #56
    ldr     d2, [x9, x7, lsl #3]
    tbl     v2.8b, {v1.16b}, v2.8b
    str     d2, [x5]
    add     x5, x5, x8, lsr #56

    mov     x6, v5.d[1]
    mul     x7, x6, x10
    mul     x8, x6, x11
    lsr     x7, x7, #56
    ldr     d2, [x9, x7, lsl #3]
    tbl     v2.8b, {v7.16b}, v2.8b
    str     d2, [x5]
    add     x5, x5, x8, lsr #56

    subs    x14, x14, #1
    b.ne    Ldense_loop

    cmp     x1, x4
    b.hi    Lrest                       // fewer than 65 elements left
    cmp     x5, x17
    b.ls    Lsparse                     // density fell to <= 1/8
    // Grow run length up to 16 steps (512 elements), clamped to remaining.
    sub     x13, x16, x1
    sub     x13, x13, #1                // remaining - 1, >= 64
    lsr     x14, x13, #5                // full 32-element steps left
    mov     x15, #16
    cmp     x14, x15
    csel    x14, x14, x15, lo
    b       Ldense

Lrest:
    sub     x3, x16, x1                 // elements left (<= 64)
Ltail_setup:
    cmp     x3, #8
    b.lo    Lscalar_check
    movi    v17.16b, #1
    adrp    x9, Lshuffle@PAGE
    add     x9, x9, Lshuffle@PAGEOFF
    mov     x10, #0x4080
    movk    x10, #0x1020, lsl #16
    movk    x10, #0x0408, lsl #32
    movk    x10, #0x0102, lsl #48
    mov     x11, #0x0101010101010101
Ltail8:
    ldr     d4, [x1], #8
    ldr     d0, [x0], #8
    umin    v4.8b, v4.8b, v17.8b
    fmov    x6, d4
    mul     x7, x6, x10
    mul     x8, x6, x11
    lsr     x7, x7, #56
    ldr     d2, [x9, x7, lsl #3]
    tbl     v2.8b, {v0.16b}, v2.8b
    str     d2, [x5]
    add     x5, x5, x8, lsr #56
    sub     x3, x3, #8
    cmp     x3, #8
    b.hs    Ltail8

Lscalar_check:
    cbz     x3, Ldone
Lscalar:
    ldrb    w6, [x0], #1
    strb    w6, [x5]
    ldrb    w7, [x1], #1
    cmp     w7, #0
    cset    x7, ne
    add     x5, x5, x7
    subs    x3, x3, #1
    b.ne    Lscalar
Ldone:
    sub     x0, x5, x2
    ret
