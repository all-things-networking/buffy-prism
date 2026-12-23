// A simulator, written by hand, for switches that share one link with a limited buffer. It shares no code with
// certsyn. The program of the switches is a table:
//
//   cc -O3 -o deadline_sim deadline_sim.c
//   ./deadline_sim SWITCHES RATE ROOM SECONDS SEED  G H KEEP  STATES  THRESHOLD AFTER_SEND AFTER_ANY_OTHER_STEP ...
//
// In state s, flow 0 goes if it holds at least the s-th threshold, unless flow 1 holds G or more and flow 0 fewer
// than H. A packet of flow 0 that finds KEEP others at its switch is dropped (KEEP is at most 40). The link sends
// RATE packets per step, keeps up to ROOM after that, and loses the rest.
//
// Output: packets of flow 0 that came, that the switches lost, and that the link lost; the same two for flow 1
// (it does not use the link); then how many packets of flow 0 took 0, 1, 2, ... steps until they left the
// link, and how many waited 0, 1, 2, ... steps at their switch. A line for each of the three.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define CAP 40
#define BINS 400
static uint64_t s[4];
static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next(void) {
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
}
#define P(p) ((uint32_t)((p) * 4294967296.0))
static int on[64], q0[64], q1[64], state[64], head[64];
static int64_t came[64][64], ring[1024];
static uint64_t took[BINS], waited[BINS];

int main(int argc, char **argv) {
    int n = atoi(argv[1]), rate = atoi(argv[2]), room = atoi(argv[3]), g = atoi(argv[6]), h = atoi(argv[7]);
    int keep = atoi(argv[8]), m = atoi(argv[9]);
    int t[16], sent[16], held[16];
    for (int i = 0; i < m; i++) t[i] = atoi(argv[10 + 3 * i]), sent[i] = atoi(argv[11 + 3 * i]), held[i] = atoi(argv[12 + 3 * i]);
    double limit = atof(argv[4]);
    uint64_t z = strtoull(argv[5], 0, 10) * 0x9E3779B97F4A7C15ull + 7;
    for (int i = 0; i < 4; i++) {
        uint64_t y = (z += 0x9E3779B97F4A7C15ull);
        y = (y ^ (y >> 30)) * 0xBF58476D1CE4E5B9ull; y = (y ^ (y >> 27)) * 0x94D049BB133111EBull; s[i] = y ^ (y >> 31);
    }
    uint64_t in0 = 0, lost0 = 0, over = 0, in1 = 0, lost1 = 0, first = 0, last = 0;
    clock_t began = clock();
    for (int64_t now = 0;; now++) {
        if ((now & 65535) == 0 && (double)(clock() - began) / CLOCKS_PER_SEC > limit) break;
        int warm = now > 20000;
        for (int i = 0; i < n; i++) {
            uint64_t x = next(), y = next();
            on[i] = (uint32_t)x < (on[i] ? P(0.8) : P(0.2));
            uint32_t u = x >> 32;
            int k = on[i] ? (u < P(0.6)) + (u < P(0.3)) : u < P(0.1);
            if (warm) in0 += k;
            for (; k; k--) {
                if (q0[i] < keep) came[i][(head[i] + q0[i]++) & 63] = now;
                else if (warm) lost0++;
            }
            if ((uint32_t)y < P(0.35)) {
                if (warm) in1++;
                if (q1[i] < CAP) q1[i]++;
                else if (warm) lost1++;
            }
            int go = q0[i] > 0 && q0[i] >= t[state[i]] && (q1[i] < g || q0[i] >= h);
            if (go) {
                int64_t c = came[i][head[i]++ & 63];
                q0[i]--;
                ring[last++ & 1023] = c;
                if (warm) waited[now - c < BINS ? now - c : BINS - 1]++;
            } else if (q1[i]) q1[i]--;
            state[i] = go ? sent[state[i]] : held[state[i]];
        }
        for (int k = 0; k < rate && first < last; k++) {
            int64_t d = now - ring[first++ & 1023];
            if (warm) took[d < BINS ? d : BINS - 1]++;
        }
        for (; last - first > (uint64_t)room; last--) if (warm) over++;            // the packets that came last
    }
    printf("%llu %llu %llu %llu %llu\n", (unsigned long long)in0, (unsigned long long)lost0, (unsigned long long)over,
           (unsigned long long)in1, (unsigned long long)lost1);
    for (int k = 0; k < BINS; k++) printf("%llu ", (unsigned long long)took[k]);
    printf("\n");
    for (int k = 0; k < BINS; k++) printf("%llu ", (unsigned long long)waited[k]);
    printf("\n");
}
