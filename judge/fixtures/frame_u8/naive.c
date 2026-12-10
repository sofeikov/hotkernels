// A fixture that ships as C: it has no kernel.s on either architecture, so
// its naive reference is the kernel, and the stack rule reads its compiled
// code. It keeps sixteen tables of 256 counters on the stack, a frame of
// 32 KB, eight pages, which the compiler must lower a page at a time. The
// switch on the low four bits of each element has a case for every value,
// which compilers lower to a jump table: an indirect branch inside the frame.
//
// Each element v, with c its low four bits, adds 3c + 1 to the counter of
// v ^ 7c in table c, and 1 to the counter of v >> 1 in table (c + 5) mod 16.
// counts[v] is the sum of the counters of v over the sixteen tables.
#define TABLES 16
#define VALUES 256
#define CASE(c) \
    case c: tables[c][x[i] ^ (7 * c)] += 3 * c + 1; tables[(c + 5) % TABLES][x[i] >> 1]++; break;

void frame_u8(const uint8_t *x, int64_t *counts, size_t n) {
    int64_t tables[TABLES][VALUES] = {{0}};
    for (size_t i = 0; i < n; i++) {
        switch (x[i] & (TABLES - 1)) {
            CASE(0) CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7)
            CASE(8) CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15)
        }
    }
    for (size_t v = 0; v < VALUES; v++) {
        int64_t total = 0;
        for (size_t t = 0; t < TABLES; t++) total += tables[t][v];
        counts[v] = total;
    }
}
