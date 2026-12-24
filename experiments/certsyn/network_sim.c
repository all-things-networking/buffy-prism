// A simulator, written by hand, for edge switches and links with limited room along paths. It shares no
// code with certsyn, and counts the packets of flow 0 that are lost.
//
//   cc -O3 -o network_sim network_sim.c
//   ./network_sim T0,T1,T2,T3 SECONDS SEED  SWITCHES RATE ROOM NEXT  SWITCHES RATE ROOM NEXT ...
//
// A switch that sent r packets of flow 0 in a row (up to 3) sends the next one if it holds at least Tr. Every link
// has its own switches, a rate, the packets it can keep after sending, and the number of the link it
// feeds, or -1. A link comes before the one it feeds. Output: steps, packets that came, packets lost at
// the switches, and packets lost at every link.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define CAP 40
static uint64_t s[4];
static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next(void) {
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
}
#define P(p) ((uint32_t)((p) * 4294967296.0))

int main(int argc, char **argv) {
    int T[4], sw[16], rate[16], room[16], to[16], links = 0, on[256] = {0}, q[256] = {0}, reg[256] = {0}, held[16] = {0}, in[17] = {0};
    sscanf(argv[1], "%d,%d,%d,%d", T, T + 1, T + 2, T + 3);
    double limit = atof(argv[2]);
    uint64_t z = strtoull(argv[3], 0, 10) * 0xD1342543DE82EF95ull + 0x5851F42D4C957F2Dull, came = 0, first = 0, lost[16] = {0}, steps = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t y = (z += 0x9E3779B97F4A7C15ull);
        y = (y ^ (y >> 30)) * 0xBF58476D1CE4E5B9ull; y = (y ^ (y >> 27)) * 0x94D049BB133111EBull; s[i] = y ^ (y >> 31);
    }
    for (int i = 4; i + 3 < argc; i += 4, links++) sw[links] = atoi(argv[i]), rate[links] = atoi(argv[i + 1]), room[links] = atoi(argv[i + 2]), to[links] = atoi(argv[i + 3]);
    clock_t began = clock();
    for (int64_t n = 0;; n++) {
        if ((n & 65535) == 0 && (double)(clock() - began) / CLOCKS_PER_SEC > limit) break;
        int warm = n >= 20000, i = 0;
        steps += warm;
        for (int l = 0; l < links; l++) {
            int a = in[l];
            in[l] = 0;
            for (int e = i + sw[l]; i < e; i++) {
                uint64_t x = next();
                on[i] = (uint32_t)x < (on[i] ? P(0.8) : P(0.2));
                uint32_t u = x >> 32;
                int k = on[i] ? (u < P(0.6)) + (u < P(0.3)) : u < P(0.1), over = q[i] + k - CAP;
                if (over < 0) over = 0;
                q[i] += k - over;
                if (warm) came += k, first += over;
                int go = q[i] > 0 && q[i] >= T[reg[i]];
                q[i] -= go; a += go;
                reg[i] = go ? (reg[i] < 3 ? reg[i] + 1 : 3) : 0;
            }
            int all = held[l] + a, out = all < rate[l] ? all : rate[l], rest = all - out, over = rest > room[l] ? rest - room[l] : 0;
            held[l] = rest - over;
            if (warm) lost[l] += over;
            if (to[l] >= 0) in[to[l]] += out;
        }
    }
    printf("%llu %llu %llu", (unsigned long long)steps, (unsigned long long)came, (unsigned long long)first);
    for (int l = 0; l < links; l++) printf(" %llu", (unsigned long long)lost[l]);
    printf("\n");
}
