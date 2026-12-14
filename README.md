# `crdt-core`

> [!WARNING]
> **NB: Beta software — use with caution.** This crate is in beta and under active development; public APIs and interfaces may change without further notice prior to `1.0`.

Pure-Rust, runtime-agnostic, **`#![no_std]` + `alloc`**, **zero-dependency** **Delta-State Conflict-Free Replicated Data Types (CRDTs)** generic over any ordered replica identifier `N: Copy + Ord`.

`#![forbid(unsafe_code)]` · Zero dependencies · Join-semilattice verified (`merge` associative, commutative, idempotent) · Ready for Glommio `io_uring`, Tokio, `smol`, embedded targets, deterministic simulation (DST), Stateright exhaustive model checking, and Kani SMT verification.

---

## Features

- **Join-semilattice [`Crdt`] trait:** Every CRDT implements `merge(&mut self, other: &Self) -> bool`, returning `true` iff local state strictly changed so anti-entropy gossip loops terminate immediately on convergence.
- **Five delta-state CRDTs generic over replica ID `N`:**
  - [`GCounter<N>`]: Grow-only per-replica counter returning minimal 1-entry deltas on `increment`.
  - [`PNCounter<N>`]: Positive-negative counter backed by paired [`GCounter`]s with exact `i128` net values.
  - [`LWWRegister<V, N>`]: Last-write-wins register with deterministic `(timestamp, replica_id)` tie-breaking and automatic monotonic local timestamp advancement.
  - [`ORSet<T, N>`]: Add-wins Observed-Remove Set tagged with unique per-replica `(N, seq)` causal dots and minimal add/remove delta propagation.
  - [`LWWMap<K, V, N>`]: Last-write-wins map storing per-key `LWWRegister<Option<V>, N>` slots for deterministic updates and tombstone deletions.
- **Bounded binary wire codec:** [`CrdtData<N>`], [`ReplicaIdCodec`], [`encode_crdt_data`], and [`decode_crdt_data`] enforce strict pre-allocation limits (`MAX_CRDT_ENTRIES`, `MAX_CRDT_VALUE_BYTES`) and reject truncated payloads, invalid tags, and trailing bytes.

---

## Quick Start

```rust
use crdt_core::{Crdt, GCounter, ORSet};

let mut r1 = GCounter::<u32>::new();
let mut r2 = GCounter::<u32>::new();

let d1 = r1.increment(1, 5);
let d2 = r2.increment(2, 3);

assert!(r1.merge(&d2));
assert!(r2.merge(&d1));
assert!(!r1.merge(&d2)); // strictly idempotent
assert_eq!(r1.value(), 8);
assert_eq!(r1, r2);

let mut s1 = ORSet::<&str, u32>::new();
let mut s2 = ORSet::<&str, u32>::new();
let add_delta = s1.add(1, "alpha");
assert!(s2.merge(&add_delta));
let rm_delta = s2.remove(&"alpha");
let concurrent_readd = s1.add(1, "alpha"); // concurrent with remove
assert!(s1.merge(&rm_delta));
assert!(s2.merge(&concurrent_readd));
assert!(s1.contains(&"alpha")); // add-wins semantics
assert_eq!(s1, s2);
```

---

## Verification

```bash
cargo test
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

Includes unit tests for every CRDT type, algebraic semilattice property checks, hostile/truncated binary codec fuzzing, an exhaustive **Stateright BFS** multi-replica convergence model (`CrdtConvergenceModel`), and `#[cfg(kani)]` SMT harnesses.

---

## License

Dual-licensed under either [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option.
