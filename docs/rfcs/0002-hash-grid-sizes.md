# RFC 0002 · Validate perceptual hash sizes during planning

- **Status** proposed
- **Affects** `image.analyze.perceptual-hash@1`

## Problem

`bin/cw plan image.analyze.perceptual-hash examples/landscape.png --hash-size 12` accepts the job. The wavelet hash requires a power of two, so the same job fails when it runs.

## Proposal

Replace the integer range in the contract with the supported values. Keep the default and all four output hashes.

```yaml
hash_size:
  type: integer
  enum: [4, 8, 16, 32]
  default: 8
  description: hash grid size (8 gives a 64-bit hash)
```

The existing enum validator can reject unsupported sizes with `setting.invalid` before a provider starts. Both `cw describe` and the generated reference can read the same choices.

## Compatibility

All currently successful sizes keep their outputs. A caller that only plans a job will see an earlier error for unsupported integers. A patch release of the current contract should cover that change.

## Alternatives

Rounding 12 to 8 or 16 changes the hash length. Dropping the wavelet hash would leave the result incomplete. Rejecting the value during planning gives the caller a chance to choose the size.
