// Quhash v1, OpenCL C 1.2. One work item per table row or candidate.
// prepare supports offsets. evaluate and search start at offset zero. Check buffers
// and nonce ranges on the host. Verify any winning candidate on the CPU.

// Standard SHA-256, FIPS 180-4, sections 4.1.2, 4.2.2, 5 and 6.2.
__constant uint SHA256_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,
    0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,
    0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,
    0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,
    0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,
    0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,
    0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,
    0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,
    0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static inline uint be32(const uchar *src) {
    return ((uint)src[0] << 24) | ((uint)src[1] << 16)
         | ((uint)src[2] << 8) | (uint)src[3];
}

static inline void put32(uchar *dst, uint val) {
    for (uint i = 0; i < 4; ++i) dst[i] = (uchar)(val >> (24 - 8 * i));
}

static inline uint ror32(uint x, uint n) {
    return (x >> n) | (x << (32U - n));
}

// All protocol inputs here fit in two padded blocks (len <= 119).
// The first 32 bytes contain the digest on return.
static inline void sha256_short(uchar *buf, uint len) {
    uint iv[8] = {0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
                  0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U};
    const uint padded = (len < 56) ? 64 : 128;
    buf[len] = 0x80;
    for (uint i = len + 1; i < padded - 4; ++i) buf[i] = 0;
    put32(buf + padded - 4, len * 8);
    for (uint pos = 0; pos < padded; pos += 64) {
        uint w[64];
        for (uint i = 0; i < 16; ++i) w[i] = be32(buf + pos + 4*i);
        for (uint i = 16; i < 64; ++i) {
            uint x = w[i-15], y = w[i-2];
            uint s0 = ror32(x,7) ^ ror32(x,18) ^ (x >> 3);
            uint s1 = ror32(y,17) ^ ror32(y,19) ^ (y >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint a = iv[0], b = iv[1], c = iv[2], d = iv[3];
        uint e = iv[4], f = iv[5], g = iv[6], h = iv[7];
        for (uint i = 0; i < 64; ++i) {
            uint s1 = ror32(e,6) ^ ror32(e,11) ^ ror32(e,25);
            uint ch = (e & f) ^ (~e & g);
            uint t1 = h + s1 + ch + SHA256_K[i] + w[i];
            uint s0 = ror32(a,2) ^ ror32(a,13) ^ ror32(a,22);
            uint maj = (a & b) ^ (a & c) ^ (b & c);
            uint t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        iv[0] += a; iv[1] += b; iv[2] += c; iv[3] += d;
        iv[4] += e; iv[5] += f; iv[6] += g; iv[7] += h;
    }
    for (uint i = 0; i < 8; ++i) put32(buf + 4*i, iv[i]);
}

__kernel void prepare(__global const uchar *seed, __global uchar *table) {
    size_t index = get_global_id(0);
    uchar buf[128];
    for (uint i = 0; i < 32; ++i) buf[i] = seed[i];
    put32(buf + 32, (uint)index);
    sha256_short(buf, 36);
    for (uint i = 1; i < 32; ++i) sha256_short(buf, 32);
    for (uint i = 0; i < 32; ++i) table[32*index + i] = buf[i];
}

__constant uchar FINAL_PREFIX[] = "Quhash/1/final";

// Leave the digest of one nonce in the first 32 bytes of buf.
static inline void attempt(uchar *buf, __global const uchar *work, __global const uchar *table,
                           uint rows_log2, uint high, uint low) {
    const uint per_bank = 1U << (rows_log2 - 3);
    for (uint i = 0; i < 32; ++i) buf[i] = work[i];
    put32(buf + 32, high);
    put32(buf + 36, low);
    sha256_short(buf, 40);
    for (uint pass = 0; pass < 4; ++pass) {
        const uint start = buf[0] & 7U, stride = (buf[1] & 7U) | 1U;
        for (uint j = 0; j < 8; ++j) {
            const uint bank = (start + j * stride) & 7U;
            const size_t row = bank * per_bank + (be32(buf + 4) & (per_bank - 1));
            for (uint i = 0; i < 32; ++i) buf[32+i] = table[32*row+i];
            sha256_short(buf, 64);
        }
    }
    const uint prefix = sizeof(FINAL_PREFIX) - 1;
    for (uint i = 0; i < 32; ++i) buf[prefix + 32 + i] = buf[i];
    for (uint i = 0; i < 32; ++i) buf[prefix + i] = work[i];
    for (uint i = 0; i < prefix; ++i) buf[i] = FINAL_PREFIX[i];
    sha256_short(buf, prefix + 64);
}

__kernel void evaluate(__global const uchar *work, __global const uchar *table,
                       uint rows_log2, ulong first, __global uchar *out) {
    size_t item = get_global_id(0);
    const ulong nonce = first + (ulong)item;
    uchar buf[128];
    attempt(buf, work, table, rows_log2, (uint)(nonce >> 32), (uint)nonce);
    for (uint i = 0; i < 32; ++i) out[item*32+i] = buf[i];
}

// Write 1 for a digest at or below the big-endian target and 0 otherwise.
__kernel void search(__global const uchar *work, __global const uchar *table,
                     uint rows_log2, ulong first, __global const uchar *target,
                     __global uchar *hits) {
    size_t item = get_global_id(0);
    const ulong nonce = first + (ulong)item;
    uchar buf[128];
    attempt(buf, work, table, rows_log2, (uint)(nonce >> 32), (uint)nonce);
    uint i = 0;
    while (i < 31 && buf[i] == target[i]) ++i;
    hits[item] = buf[i] <= target[i] ? 1 : 0;
}
