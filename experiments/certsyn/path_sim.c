// A simulator, written by hand, for switches and links along paths. It shares no code with certsyn.
//
//   cc -O3 -o path_sim path_sim.c
//   ./path_sim THRESHOLDS SECONDS SEED  SWITCHES RATE NEXT  SWITCHES RATE NEXT ...
//
// THRESHOLDS is "scan" for `q0 >= 38 || q1 < 2`, or four numbers a,b,c,d: with r packets of flow 0 sent in a
// row (up to 3), flow 0 goes first when it holds at least the r-th number. Every link has its own
// switches, a rate and the number of the link it feeds, or -1. A link comes before the one it feeds.
//
// Output: one line per link with the count of steps after which it held 0, 1, 2, ... packets, then three
// lines for the packets that start at a switch of link 0: how many waited 0, 1, 2, ... steps at the switch,
// at all links together, and in total. A packet that is sent on in the step in which it came waits 0 steps.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define CAP 40
#define RING 4096
#define BINS 600
typedef struct { int64_t in, out; int first; } Packet;      // came to the switch, left it, starts at link 0
static uint64_t s[4];
static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next(void) {
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
}
#define P(p) ((uint32_t)((p) * 4294967296.0))
static int on[256], q0[256], q1[256], reg[256], head[256], links, sw[16], rate[16], to[16];
static int64_t came[256][64];
static Packet ring[16][RING];
static uint64_t first[16], last[16], held[16][BINS], waits[3][BINS];
static void count(uint64_t *h, int64_t v) { h[v < BINS ? v : BINS - 1]++; }

int main(int argc, char **argv) {
    int scan = !strcmp(argv[1], "scan"), T[4] = {0};
    if (!scan) sscanf(argv[1], "%d,%d,%d,%d", T, T + 1, T + 2, T + 3);
    double limit = atof(argv[2]);
    uint64_t z = strtoull(argv[3], 0, 10) * 0x9E3779B97F4A7C15ull + 1;
    for (int i = 0; i < 4; i++) {
        uint64_t y = (z += 0x9E3779B97F4A7C15ull);
        y = (y ^ (y >> 30)) * 0xBF58476D1CE4E5B9ull; y = (y ^ (y >> 27)) * 0x94D049BB133111EBull; s[i] = y ^ (y >> 31);
    }
    for (int i = 4; i + 2 < argc; i += 3, links++) sw[links] = atoi(argv[i]), rate[links] = atoi(argv[i + 1]), to[links] = atoi(argv[i + 2]);
    clock_t began = clock();
    for (int64_t n = 0;; n++) {
        if ((n & 65535) == 0 && (double)(clock() - began) / CLOCKS_PER_SEC > limit) break;
        int warm = n > 20000, i = 0;
        for (int l = 0; l < links; l++) {
            for (int e = i + sw[l]; i < e; i++) {
                uint64_t x = next(), y = next();
                on[i] = (uint32_t)x < (on[i] ? P(0.8) : P(0.2));
                uint32_t u = x >> 32;
                int k = on[i] ? (u < P(0.6)) + (u < P(0.3)) : u < P(0.1);
                for (; k && q0[i] < CAP; k--) came[i][(head[i] + q0[i]++) & 63] = n;
                if ((uint32_t)y < P(0.35) && q1[i] < CAP) q1[i]++;
                int go = q0[i] > 0 && (scan ? q1[i] == 0 || q0[i] >= 38 || q1[i] < 2 : q0[i] >= T[reg[i]]);
                if (go) {
                    Packet p = {came[i][head[i]++ & 63], n, l == 0};
                    q0[i]--;
                    ring[l][last[l]++ % RING] = p;
                } else if (q1[i]) q1[i]--;
                reg[i] = go ? (reg[i] < 3 ? reg[i] + 1 : 3) : 0;
            }
            for (int k = 0; k < rate[l] && first[l] < last[l]; k++) {
                Packet p = ring[l][first[l]++ % RING];
                if (to[l] >= 0) ring[to[l]][last[to[l]]++ % RING] = p;
                else if (warm && p.first) count(waits[0], p.out - p.in), count(waits[1], n - p.out), count(waits[2], n - p.in);
            }
            if (last[l] - first[l] >= RING - 64) return fprintf(stderr, "a link holds too many packets\n"), 1;
            if (warm) count(held[l], last[l] - first[l]);
        }
    }
    for (int l = 0; l < links + 3; l++) {
        uint64_t *h = l < links ? held[l] : waits[l - links];
        for (int k = 0; k < BINS; k++) printf("%llu ", (unsigned long long)h[k]);
        printf("\n");
    }
}
