# Quhash/1 proof of work

A verifier takes the expected context from a trusted source and checks a separate proof. The [Python reference](../quhash.py) and [Node.js verifier](../verify.mjs) use the same byte encoding.

## Inputs

The context has exactly six fields. The proof has exactly two. Each CLI input file holds one UTF-8 JSON object, with an optional byte order mark, no duplicate keys and a maximum size of 4,096 bytes.

| Object | Fields | Encoding |
| --- | --- | --- |
| Context | `profile` | One of the names below |
| Context | `network` | JSON integer from 1 through 4,294,967,295 |
| Context | `height` | Unsigned 64-bit decimal string |
| Context | `anchor`, `header`, `target` | Each is 32 bytes encoded as 64 lowercase hexadecimal digits. The target must be positive. |
| Proof | `nonce` | Unsigned 64-bit decimal string |
| Proof | `digest` | 32 bytes encoded as 64 lowercase hexadecimal digits |

Decimal strings contain only ASCII digits, with no leading zeros except for `"0"`. Decode all fields before hashing.

| Profile | ID | Rows | Full table |
| --- | ---: | ---: | ---: |
| `demo` | 0 | 4,096 | 128 KiB |
| `lab` | 1 | 262,144 | 8 MiB |
| `field` | 2 | 33,554,432 | 1 GiB |

## Computation

`H` applies SHA-256 to its arguments concatenated in order and returns 32 raw bytes. Quoted labels are ASCII without a terminator. `u8`, `u32` and `u64` encode unsigned integers in big-endian order at the indicated bit width.

```text
epoch = floor(height / 4096)
seed  = H("Quhash/1/epoch", u8(id), u32(network), u64(epoch), anchor)
work  = H("Quhash/1/work", seed, u64(height), header, target)
```

For row `i`, compute `H(seed, u32(i))` and hash the result 31 more times. Implementations can precompute the rows or generate them on demand.

Each of four passes visits all eight banks. Choose the starting bank and stride once per pass. For each read, `read32be(state, 4)` reads bytes 4 through 7 of the current state as an unsigned big-endian integer. Offsets start at zero.

```text
width = rows / 8
state = H(work, u64(nonce))
repeat 4 times
    start  = state[0] & 7
    stride = (state[1] & 7) | 1
    for lane from 0 through 7
        bank  = (start + lane * stride) & 7
        index = bank * width + (read32be(state, 4) & (width - 1))
        state = H(state, row(index))
digest = H("Quhash/1/final", work, state)
```

Accept a validly encoded proof only when the computed digest matches the claimed digest and is less than or equal to the target. Compare both values as unsigned big-endian integers.

## Demo vector

Run `python3 quhash.py example` to reproduce this context.

```json
{
  "profile": "demo",
  "network": 1,
  "height": "4096",
  "anchor": "828c118cb720c73b885008935b976cca98b49b5eff08445e8ba3cde0394eac5d",
  "header": "ea35635673629c562b2cf12d6cfa7a0e40713e387768d3c8f651f70995dec3e8",
  "target": "00ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
}
```

Scanning from nonce zero yields this first accepted proof.

```json
{
  "nonce": "182",
  "digest": "00e9d8cc813393721ae3f93a2c5df0fc32a6b577ca21ab9524beaf52e32c24fa"
}
```

[Reference tests](../tests/test_quhash.py) cover all three profiles, epoch boundaries and the largest unsigned 64-bit nonce.
