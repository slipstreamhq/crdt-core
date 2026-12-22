//! Pure-Rust, runtime-agnostic `#![no_std]` + `alloc` Delta-State Conflict-Free
//! Replicated Data Types (CRDTs) generic over any ordered replica identifier `N`.
//!
//! All types satisfy the join-semilattice laws (**associative**, **commutative**,
//! **idempotent**) and return minimal deltas from mutating operations for
//! low-bandwidth peer-to-peer replication:
//!
//! - [`GCounter<N>`]: Grow-only per-replica counter returning 1-entry deltas on increment.
//! - [`PNCounter<N>`]: Positive-negative counter backed by paired [`GCounter`]s.
//! - [`LWWRegister<V, N>`]: Last-write-wins register with deterministic `(timestamp, N)`
//!   tie-breaking and monotonic local clock advancement.
//! - [`ORSet<T, N>`]: Add-wins Observed-Remove Set using unique `(N, seq)` causal dots
//!   with minimal add/remove delta propagation.
//! - [`LWWMap<K, V, N>`]: Last-write-wins key-value map with tombstone deletions.
//! - [`CrdtData<N>`]: Polymorphic byte-payload CRDT with bounded binary codec
//!   ([`encode_crdt_data`] / [`decode_crdt_data`]) via [`ReplicaIdCodec`].

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(doc, deny(rustdoc::broken_intra_doc_links))]

extern crate alloc;
#[cfg(test)]
extern crate std;

use alloc::{
    collections::{BTreeMap, BTreeSet},
    vec::Vec,
};
use core::fmt;

/// Maximum UTF-8 byte length of a distributed CRDT key name.
pub const MAX_CRDT_KEY_BYTES: usize = 256;

/// Maximum number of entries/dots carried in a single encoded [`CrdtData`] payload.
pub const MAX_CRDT_ENTRIES: usize = 16_384;

/// Maximum byte length of a single CRDT element/value payload (64 KiB).
pub const MAX_CRDT_VALUE_BYTES: usize = 64 * 1024;

/// Unique causal identifier `(replica_id, sequence)` tagging one [`ORSet`] insertion.
pub type CrdtDot<N> = (N, u64);

/// Join-semilattice merge trait satisfied by every CRDT in this crate.
///
/// Implementations MUST be associative, commutative, and idempotent, and return
/// `true` iff `self` strictly changed as a result of merging `other` (preventing
/// redundant anti-entropy gossip loops).
pub trait Crdt {
    /// Merges `other` (full state or delta) into `self`, returning `true` iff `self` changed.
    fn merge(&mut self, other: &Self) -> bool;
}

/// Errors returned by [`encode_crdt_data`] and [`decode_crdt_data`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrdtCodecError {
    /// Payload ended unexpectedly before the expected fields were decoded.
    Truncated,
    /// Trailing unconsumed bytes remained after decoding a valid CRDT payload.
    TrailingBytes(usize),
    /// An encoded count or byte payload exceeded the configured safety ceiling.
    LimitExceeded {
        /// Actual observed or encoded length/count.
        len: usize,
        /// Hard maximum permitted limit.
        max: usize,
    },
    /// Wire enum discriminant byte was outside the valid tag set.
    InvalidTag {
        /// Name of the field carrying the invalid tag.
        field: &'static str,
        /// Raw invalid byte value.
        value: u8,
    },
    /// Replica identifier bytes could not be decoded as a valid `N`.
    InvalidReplicaId,
}

impl fmt::Display for CrdtCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("truncated CRDT payload"),
            Self::TrailingBytes(n) => write!(f, "trailing {n} byte(s) after CRDT payload"),
            Self::LimitExceeded { len, max } => {
                write!(f, "CRDT payload size/count {len} exceeds maximum {max}")
            }
            Self::InvalidTag { field, value } => {
                write!(f, "invalid CRDT discriminant tag {value} for field `{field}`")
            }
            Self::InvalidReplicaId => f.write_str("invalid CRDT replica identifier"),
        }
    }
}

impl core::error::Error for CrdtCodecError {}

/// Binary wire codec for replica identifiers used inside [`encode_crdt_data`] and
/// [`decode_crdt_data`].
///
/// Built-in implementations are provided for fixed-width unsigned integers (`u32`,
/// `u64`, `u128`) and `[u8; 16]` in canonical little-endian byte order.
pub trait ReplicaIdCodec: Sized {
    /// Appends this replica identifier's wire representation to `out`.
    fn encode_replica_id(&self, out: &mut Vec<u8>) -> Result<(), CrdtCodecError>;

    /// Appends the placeholder replica identifier written for unset [`LWWRegister`]s.
    fn encode_unset_replica_id(out: &mut Vec<u8>) -> Result<(), CrdtCodecError>;

    /// Decodes a replica identifier from `bytes` starting at `*pos`, advancing `*pos`.
    fn decode_replica_id(bytes: &[u8], pos: &mut usize) -> Result<Self, CrdtCodecError>;
}

fn read_exact_slice<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    len: usize,
) -> Result<&'a [u8], CrdtCodecError> {
    let end = pos.checked_add(len).ok_or(CrdtCodecError::Truncated)?;
    if end > bytes.len() {
        return Err(CrdtCodecError::Truncated);
    }
    let slice = &bytes[*pos..end];
    *pos = end;
    Ok(slice)
}

impl ReplicaIdCodec for u32 {
    #[inline]
    fn encode_replica_id(&self, out: &mut Vec<u8>) -> Result<(), CrdtCodecError> {
        out.extend_from_slice(&self.to_le_bytes());
        Ok(())
    }

    #[inline]
    fn encode_unset_replica_id(out: &mut Vec<u8>) -> Result<(), CrdtCodecError> {
        out.extend_from_slice(&0u32.to_le_bytes());
        Ok(())
    }

    #[inline]
    fn decode_replica_id(bytes: &[u8], pos: &mut usize) -> Result<Self, CrdtCodecError> {
        let b = read_exact_slice(bytes, pos, 4)?;
        Ok(Self::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

impl ReplicaIdCodec for u64 {
    #[inline]
    fn encode_replica_id(&self, out: &mut Vec<u8>) -> Result<(), CrdtCodecError> {
        out.extend_from_slice(&self.to_le_bytes());
        Ok(())
    }

    #[inline]
    fn encode_unset_replica_id(out: &mut Vec<u8>) -> Result<(), CrdtCodecError> {
        out.extend_from_slice(&0u64.to_le_bytes());
        Ok(())
    }

    #[inline]
    fn decode_replica_id(bytes: &[u8], pos: &mut usize) -> Result<Self, CrdtCodecError> {
        let b = read_exact_slice(bytes, pos, 8)?;
        Ok(Self::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

impl ReplicaIdCodec for u128 {
    #[inline]
    fn encode_replica_id(&self, out: &mut Vec<u8>) -> Result<(), CrdtCodecError> {
        out.extend_from_slice(&self.to_le_bytes());
        Ok(())
    }

    #[inline]
    fn encode_unset_replica_id(out: &mut Vec<u8>) -> Result<(), CrdtCodecError> {
        out.extend_from_slice(&0u128.to_le_bytes());
        Ok(())
    }

    #[inline]
    fn decode_replica_id(bytes: &[u8], pos: &mut usize) -> Result<Self, CrdtCodecError> {
        let b = read_exact_slice(bytes, pos, 16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(b);
        Ok(Self::from_le_bytes(arr))
    }
}

impl ReplicaIdCodec for [u8; 16] {
    #[inline]
    fn encode_replica_id(&self, out: &mut Vec<u8>) -> Result<(), CrdtCodecError> {
        out.extend_from_slice(self);
        Ok(())
    }

    #[inline]
    fn encode_unset_replica_id(out: &mut Vec<u8>) -> Result<(), CrdtCodecError> {
        out.extend_from_slice(&[0u8; 16]);
        Ok(())
    }

    #[inline]
    fn decode_replica_id(bytes: &[u8], pos: &mut usize) -> Result<Self, CrdtCodecError> {
        let b = read_exact_slice(bytes, pos, 16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(b);
        Ok(arr)
    }
}

/// Grow-only distributed counter (`GCounter`) mapping each replica `N` to its
/// monotonically increasing count.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GCounter<N> {
    counts: BTreeMap<N, u64>,
}

impl<N> Default for GCounter<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N> GCounter<N> {
    /// Creates a zeroed [`GCounter`].
    pub const fn new() -> Self {
        Self {
            counts: BTreeMap::new(),
        }
    }

    /// Returns the total saturating sum across all replicas.
    pub fn value(&self) -> u64 {
        self.counts
            .values()
            .fold(0u64, |acc, &v| acc.saturating_add(v))
    }

    /// Returns the underlying per-replica slot map.
    #[inline]
    pub const fn slots(&self) -> &BTreeMap<N, u64> {
        &self.counts
    }
}

impl<N: Copy + Ord> GCounter<N> {
    /// Increments `node`'s local slot by `delta`, returning a minimal 1-entry delta
    /// ready for peer replication (or an empty delta when `delta == 0`).
    pub fn increment(&mut self, node: N, delta: u64) -> Self {
        if delta == 0 {
            return Self::new();
        }
        let entry = self.counts.entry(node).or_insert(0);
        *entry = entry.saturating_add(delta);
        let mut out = BTreeMap::new();
        out.insert(node, *entry);
        Self { counts: out }
    }

    /// Returns the individual counter value observed for `node` (`0` if absent).
    pub fn node_value(&self, node: N) -> u64 {
        self.counts.get(&node).copied().unwrap_or(0)
    }
}

impl<N: Copy + Ord> Crdt for GCounter<N> {
    fn merge(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (&node, &val) in &other.counts {
            if val == 0 {
                continue;
            }
            let entry = self.counts.entry(node).or_insert(0);
            if val > *entry {
                *entry = val;
                changed = true;
            }
        }
        changed
    }
}

/// Positive-negative distributed counter (`PNCounter`) supporting both increments and decrements.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PNCounter<N> {
    pos: GCounter<N>,
    neg: GCounter<N>,
}

impl<N> Default for PNCounter<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N> PNCounter<N> {
    /// Creates a zeroed [`PNCounter`].
    pub const fn new() -> Self {
        Self {
            pos: GCounter::new(),
            neg: GCounter::new(),
        }
    }

    /// Returns the exact net signed value (`positive - negative`) as `i128`.
    pub fn value(&self) -> i128 {
        i128::from(self.pos.value()) - i128::from(self.neg.value())
    }

    /// Borrows the positive [`GCounter`].
    #[inline]
    pub const fn positive(&self) -> &GCounter<N> {
        &self.pos
    }

    /// Borrows the negative [`GCounter`].
    #[inline]
    pub const fn negative(&self) -> &GCounter<N> {
        &self.neg
    }
}

impl<N: Copy + Ord> PNCounter<N> {
    /// Increments `node`'s positive counter by `delta`, returning a minimal delta.
    pub fn increment(&mut self, node: N, delta: u64) -> Self {
        Self {
            pos: self.pos.increment(node, delta),
            neg: GCounter::new(),
        }
    }

    /// Increments `node`'s negative counter by `delta`, returning a minimal delta.
    pub fn decrement(&mut self, node: N, delta: u64) -> Self {
        Self {
            pos: GCounter::new(),
            neg: self.neg.increment(node, delta),
        }
    }
}

impl<N: Copy + Ord> Crdt for PNCounter<N> {
    fn merge(&mut self, other: &Self) -> bool {
        let p = self.pos.merge(&other.pos);
        let n = self.neg.merge(&other.neg);
        p || n
    }
}

/// Last-Write-Wins Register (`LWWRegister<V, N>`) using deterministic `(timestamp, N)`
/// total ordering so concurrent writes converge identically on every replica.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LWWRegister<V, N> {
    value: Option<V>,
    timestamp: u64,
    writer: Option<N>,
}

impl<V, N> Default for LWWRegister<V, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V, N> LWWRegister<V, N> {
    /// Creates an unset [`LWWRegister`].
    pub const fn new() -> Self {
        Self {
            value: None,
            timestamp: 0,
            writer: None,
        }
    }

    /// Returns the winning value, if set.
    #[inline]
    pub const fn get(&self) -> Option<&V> {
        self.value.as_ref()
    }

    /// Returns the winning write's timestamp (`0` if unset).
    #[inline]
    pub const fn timestamp(&self) -> u64 {
        self.timestamp
    }

    /// Returns the winning write's originating replica identifier, if set.
    #[inline]
    pub const fn writer(&self) -> Option<N>
    where
        N: Copy,
    {
        self.writer
    }
}

impl<V, N: Copy + Ord> LWWRegister<V, N> {
    /// Writes `value` from `node`, automatically advancing `timestamp` monotonically past
    /// any previously observed timestamp so sequential local updates always win.
    pub fn set(&mut self, node: N, value: V) -> Self
    where
        V: Clone,
    {
        let ts = self.timestamp.saturating_add(1).max(1);
        self.set_at(node, ts, value)
    }

    /// Writes `value` from `node` at explicit logical/wall `timestamp` if `(timestamp, node)`
    /// strictly supersedes the current version, returning a replicable register state.
    pub fn set_at(&mut self, node: N, timestamp: u64, value: V) -> Self
    where
        V: Clone,
    {
        let candidate = Self {
            value: Some(value),
            timestamp,
            writer: Some(node),
        };
        let _ = self.merge(&candidate);
        self.clone()
    }

    fn version_key(&self) -> (u8, u64, Option<N>) {
        let present = u8::from(self.value.is_some());
        (present, self.timestamp, self.writer)
    }
}

impl<V: Clone, N: Copy + Ord> Crdt for LWWRegister<V, N> {
    fn merge(&mut self, other: &Self) -> bool {
        if other.value.is_none() {
            return false;
        }
        if other.version_key() > self.version_key() {
            self.value = other.value.clone();
            self.timestamp = other.timestamp;
            self.writer = other.writer;
            true
        } else {
            false
        }
    }
}

/// Add-Wins Observed-Remove Set (`ORSet<T, N>`) tagged with unique per-replica causal
/// [`CrdtDot`]s (`(N, seq)`).
///
/// Concurrent `add(x)` and `remove(x)` on different replicas deterministically resolve
/// in favor of `add(x)` (the newly created dot is not in the concurrent remove's
/// tombstone set), while removing all observed dots deletes `x` cleanly across the cluster.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ORSet<T: Ord, N: Ord> {
    entries: BTreeMap<T, BTreeSet<CrdtDot<N>>>,
    tombstones: BTreeSet<CrdtDot<N>>,
    next_seq: BTreeMap<N, u64>,
}

impl<T: Ord, N: Ord> Default for ORSet<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Ord, N: Ord> ORSet<T, N> {
    /// Creates an empty [`ORSet`].
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            tombstones: BTreeSet::new(),
            next_seq: BTreeMap::new(),
        }
    }

    /// Returns `true` if `item` is currently present in the set.
    #[inline]
    pub fn contains(&self, item: &T) -> bool {
        self.entries.get(item).is_some_and(|dots| !dots.is_empty())
    }

    /// Returns the number of live elements currently in the set.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the set has no live elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over all live elements in deterministic ascending order.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.entries.keys()
    }

    /// Borrows the internal active dot map.
    #[inline]
    pub const fn active_entries(&self) -> &BTreeMap<T, BTreeSet<CrdtDot<N>>> {
        &self.entries
    }

    /// Borrows the internal removed-dot tombstones.
    #[inline]
    pub const fn tombstones(&self) -> &BTreeSet<CrdtDot<N>> {
        &self.tombstones
    }
}

impl<T: Ord, N: Copy + Ord> ORSet<T, N> {
    fn alloc_dot(&mut self, node: N) -> CrdtDot<N> {
        let seq = self.next_seq.entry(node).or_insert(0);
        *seq = seq.saturating_add(1);
        (node, *seq)
    }

    fn observe_dot(&mut self, dot: CrdtDot<N>) {
        let entry = self.next_seq.entry(dot.0).or_insert(0);
        if dot.1 > *entry {
            *entry = dot.1;
        }
    }

    /// Inserts `item` on replica `node` with a fresh causal dot, returning a minimal
    /// single-dot delta ready for gossip replication.
    pub fn add(&mut self, node: N, item: T) -> Self
    where
        T: Clone,
    {
        let dot = self.alloc_dot(node);
        self.entries.entry(item.clone()).or_default().insert(dot);

        let mut delta = Self::new();
        let mut dots = BTreeSet::new();
        dots.insert(dot);
        delta.entries.insert(item, dots);
        delta.observe_dot(dot);
        delta
    }

    /// Removes all currently observed dots for `item`, returning a minimal tombstone delta
    /// (empty delta if `item` was not present).
    pub fn remove(&mut self, item: &T) -> Self
    where
        T: Clone,
    {
        let mut delta = Self::new();
        if let Some(dots) = self.entries.remove(item) {
            for dot in dots {
                self.tombstones.insert(dot);
                delta.tombstones.insert(dot);
                delta.observe_dot(dot);
            }
        }
        delta
    }
}

impl<T: Ord + Clone, N: Copy + Ord> Crdt for ORSet<T, N> {
    fn merge(&mut self, other: &Self) -> bool {
        let mut changed = false;

        for &dot in &other.tombstones {
            self.observe_dot(dot);
            if self.tombstones.insert(dot) {
                changed = true;
            }
        }

        for (item, other_dots) in &other.entries {
            for &dot in other_dots {
                self.observe_dot(dot);
                if !self.tombstones.contains(&dot) {
                    let set = self.entries.entry(item.clone()).or_default();
                    if set.insert(dot) {
                        changed = true;
                    }
                }
            }
        }

        let mut empty_items = Vec::new();
        for (item, dots) in &mut self.entries {
            let before = dots.len();
            dots.retain(|dot| !self.tombstones.contains(dot));
            if dots.len() != before {
                changed = true;
            }
            if dots.is_empty() {
                empty_items.push(item.clone());
            }
        }
        for item in empty_items {
            self.entries.remove(&item);
        }

        changed
    }
}

/// Last-Write-Wins Map (`LWWMap<K, V, N>`) storing per-key [`LWWRegister<Option<V>, N>`]
/// slots so both updates and deletions (`None` tombstones) converge deterministically.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LWWMap<K: Ord, V, N> {
    entries: BTreeMap<K, LWWRegister<Option<V>, N>>,
}

impl<K: Ord, V, N> Default for LWWMap<K, V, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord, V, N> LWWMap<K, V, N> {
    /// Creates an empty [`LWWMap`].
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Returns the current live value for `key` (`None` if absent or tombstoned).
    pub fn get(&self, key: &K) -> Option<&V> {
        self.entries
            .get(key)
            .and_then(|reg| reg.get().and_then(|opt| opt.as_ref()))
    }

    /// Returns the number of live (non-deleted) keys in the map.
    pub fn len(&self) -> usize {
        self.entries
            .values()
            .filter(|reg| reg.get().is_some_and(Option::is_some))
            .count()
    }

    /// Returns `true` if the map has no live keys.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterates over all live `(key, value)` entries in ascending key order.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries
            .iter()
            .filter_map(|(k, reg)| reg.get().and_then(|opt| opt.as_ref()).map(|v| (k, v)))
    }

    /// Borrows all internal register slots (including tombstones).
    #[inline]
    pub const fn raw_entries(&self) -> &BTreeMap<K, LWWRegister<Option<V>, N>> {
        &self.entries
    }
}

impl<K: Ord, V, N: Copy + Ord> LWWMap<K, V, N> {
    /// Inserts or updates `key -> value` on `node` with a monotonically advancing timestamp,
    /// returning a minimal 1-key delta.
    pub fn put(&mut self, node: N, key: K, value: V) -> Self
    where
        K: Clone,
        V: Clone,
    {
        let reg = self.entries.entry(key.clone()).or_default();
        let delta_reg = reg.set(node, Some(value));
        let mut delta = BTreeMap::new();
        delta.insert(key, delta_reg);
        Self { entries: delta }
    }

    /// Inserts or updates `key -> value` at explicit `timestamp`, returning a 1-key delta.
    pub fn put_at(&mut self, node: N, timestamp: u64, key: K, value: V) -> Self
    where
        K: Clone,
        V: Clone,
    {
        let reg = self.entries.entry(key.clone()).or_default();
        let delta_reg = reg.set_at(node, timestamp, Some(value));
        let mut delta = BTreeMap::new();
        delta.insert(key, delta_reg);
        Self { entries: delta }
    }

    /// Removes `key` on `node` by writing a newer `None` tombstone, returning a 1-key delta.
    pub fn remove(&mut self, node: N, key: K) -> Self
    where
        K: Clone,
        V: Clone,
    {
        let reg = self.entries.entry(key.clone()).or_default();
        let delta_reg = reg.set(node, None);
        let mut delta = BTreeMap::new();
        delta.insert(key, delta_reg);
        Self { entries: delta }
    }
}

impl<K: Ord + Clone, V: Clone, N: Copy + Ord> Crdt for LWWMap<K, V, N> {
    fn merge(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (k, other_reg) in &other.entries {
            let entry = self.entries.entry(k.clone()).or_default();
            if entry.merge(other_reg) {
                changed = true;
            }
        }
        changed
    }
}

/// Discriminant tag for binary-encoded [`CrdtData`] payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CrdtKind {
    /// [`GCounter`]
    GCounter = 1,
    /// [`PNCounter`]
    PNCounter = 2,
    /// [`LWWRegister<Vec<u8>, N>`]
    LWWRegister = 3,
    /// [`ORSet<Vec<u8>, N>`]
    ORSet = 4,
    /// [`LWWMap<Vec<u8>, Vec<u8>, N>`]
    LWWMap = 5,
}

impl fmt::Display for CrdtKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GCounter => f.write_str("GCounter"),
            Self::PNCounter => f.write_str("PNCounter"),
            Self::LWWRegister => f.write_str("LWWRegister"),
            Self::ORSet => f.write_str("ORSet"),
            Self::LWWMap => f.write_str("LWWMap"),
        }
    }
}

/// Polymorphic byte-payload CRDT value suitable for binary wire replication.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CrdtData<N: Ord> {
    /// Grow-only counter.
    GCounter(GCounter<N>),
    /// Positive-negative counter.
    PNCounter(PNCounter<N>),
    /// Last-write-wins opaque byte register.
    LWWRegister(LWWRegister<Vec<u8>, N>),
    /// Add-wins observed-remove set of opaque byte elements.
    ORSet(ORSet<Vec<u8>, N>),
    /// Last-write-wins map of opaque byte keys to opaque byte values.
    LWWMap(LWWMap<Vec<u8>, Vec<u8>, N>),
}

impl<N: Ord> CrdtData<N> {
    /// Returns the [`CrdtKind`] discriminant for this value.
    #[inline]
    pub const fn kind(&self) -> CrdtKind {
        match self {
            Self::GCounter(_) => CrdtKind::GCounter,
            Self::PNCounter(_) => CrdtKind::PNCounter,
            Self::LWWRegister(_) => CrdtKind::LWWRegister,
            Self::ORSet(_) => CrdtKind::ORSet,
            Self::LWWMap(_) => CrdtKind::LWWMap,
        }
    }

    /// Merges `other` into `self` if both share the same [`CrdtKind`].
    ///
    /// Returns `Ok(changed)` on kind match, or `Err((expected, actual))` on kind mismatch.
    pub fn try_merge(&mut self, other: &Self) -> Result<bool, (CrdtKind, CrdtKind)>
    where
        N: Copy,
    {
        match (self, other) {
            (Self::GCounter(a), Self::GCounter(b)) => Ok(a.merge(b)),
            (Self::PNCounter(a), Self::PNCounter(b)) => Ok(a.merge(b)),
            (Self::LWWRegister(a), Self::LWWRegister(b)) => Ok(a.merge(b)),
            (Self::ORSet(a), Self::ORSet(b)) => Ok(a.merge(b)),
            (Self::LWWMap(a), Self::LWWMap(b)) => Ok(a.merge(b)),
            (lhs, rhs) => Err((lhs.kind(), rhs.kind())),
        }
    }
}

fn write_gcounter_with<N, F>(
    gc: &GCounter<N>,
    out: &mut Vec<u8>,
    encode_id: &mut F,
) -> Result<(), CrdtCodecError>
where
    F: FnMut(&N, &mut Vec<u8>) -> Result<(), CrdtCodecError>,
{
    if gc.counts.len() > MAX_CRDT_ENTRIES {
        return Err(CrdtCodecError::LimitExceeded {
            len: gc.counts.len(),
            max: MAX_CRDT_ENTRIES,
        });
    }
    out.extend_from_slice(&(gc.counts.len() as u32).to_le_bytes());
    for (node, &val) in &gc.counts {
        encode_id(node, out)?;
        out.extend_from_slice(&val.to_le_bytes());
    }
    Ok(())
}

fn write_bytes_u32(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), CrdtCodecError> {
    if bytes.len() > MAX_CRDT_VALUE_BYTES {
        return Err(CrdtCodecError::LimitExceeded {
            len: bytes.len(),
            max: MAX_CRDT_VALUE_BYTES,
        });
    }
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

fn encode_opt_writer_with<N, F, U>(
    writer: Option<&N>,
    out: &mut Vec<u8>,
    encode_id: &mut F,
    encode_unset: &mut U,
) -> Result<(), CrdtCodecError>
where
    F: FnMut(&N, &mut Vec<u8>) -> Result<(), CrdtCodecError>,
    U: FnMut(&mut Vec<u8>) -> Result<(), CrdtCodecError>,
{
    match writer {
        Some(w) => encode_id(w, out),
        None => encode_unset(out),
    }
}

/// Encodes `data` into a compact, bounds-checked binary payload using explicit
/// replica-ID encoding closures (allowing foreign replica ID types without
/// implementing [`ReplicaIdCodec`]).
pub fn encode_crdt_data_with<N, F, U>(
    data: &CrdtData<N>,
    out: &mut Vec<u8>,
    mut encode_id: F,
    mut encode_unset: U,
) -> Result<(), CrdtCodecError>
where
    N: Ord,
    F: FnMut(&N, &mut Vec<u8>) -> Result<(), CrdtCodecError>,
    U: FnMut(&mut Vec<u8>) -> Result<(), CrdtCodecError>,
{
    out.push(data.kind() as u8);
    match data {
        CrdtData::GCounter(gc) => write_gcounter_with(gc, out, &mut encode_id)?,
        CrdtData::PNCounter(pn) => {
            write_gcounter_with(&pn.pos, out, &mut encode_id)?;
            write_gcounter_with(&pn.neg, out, &mut encode_id)?;
        }
        CrdtData::LWWRegister(reg) => {
            out.extend_from_slice(&reg.timestamp.to_le_bytes());
            encode_opt_writer_with(
                reg.writer.as_ref(),
                out,
                &mut encode_id,
                &mut encode_unset,
            )?;
            match &reg.value {
                None => out.push(0),
                Some(v) => {
                    out.push(1);
                    write_bytes_u32(v, out)?;
                }
            }
        }
        CrdtData::ORSet(set) => {
            let total_dots: usize = set
                .entries
                .values()
                .map(BTreeSet::len)
                .sum::<usize>()
                .saturating_add(set.tombstones.len());
            if set.entries.len() > MAX_CRDT_ENTRIES || total_dots > MAX_CRDT_ENTRIES {
                return Err(CrdtCodecError::LimitExceeded {
                    len: total_dots.max(set.entries.len()),
                    max: MAX_CRDT_ENTRIES,
                });
            }
            out.extend_from_slice(&(set.entries.len() as u32).to_le_bytes());
            for (item, dots) in &set.entries {
                write_bytes_u32(item, out)?;
                out.extend_from_slice(&(dots.len() as u32).to_le_bytes());
                for (node, seq) in dots {
                    encode_id(node, out)?;
                    out.extend_from_slice(&seq.to_le_bytes());
                }
            }
            out.extend_from_slice(&(set.tombstones.len() as u32).to_le_bytes());
            for (node, seq) in &set.tombstones {
                encode_id(node, out)?;
                out.extend_from_slice(&seq.to_le_bytes());
            }
        }
        CrdtData::LWWMap(map) => {
            if map.entries.len() > MAX_CRDT_ENTRIES {
                return Err(CrdtCodecError::LimitExceeded {
                    len: map.entries.len(),
                    max: MAX_CRDT_ENTRIES,
                });
            }
            out.extend_from_slice(&(map.entries.len() as u32).to_le_bytes());
            for (k, reg) in &map.entries {
                write_bytes_u32(k, out)?;
                out.extend_from_slice(&reg.timestamp.to_le_bytes());
                encode_opt_writer_with(
                    reg.writer.as_ref(),
                    out,
                    &mut encode_id,
                    &mut encode_unset,
                )?;
                match &reg.value {
                    None => out.push(0),
                    Some(None) => out.push(1),
                    Some(Some(v)) => {
                        out.push(2);
                        write_bytes_u32(v, out)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Encodes `data` into a compact, bounds-checked binary payload.
pub fn encode_crdt_data<N: Ord + ReplicaIdCodec>(
    data: &CrdtData<N>,
    out: &mut Vec<u8>,
) -> Result<(), CrdtCodecError> {
    encode_crdt_data_with(
        data,
        out,
        |node, buf| node.encode_replica_id(buf),
        N::encode_unset_replica_id,
    )
}

struct CrdtCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> CrdtCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], CrdtCodecError> {
        read_exact_slice(self.bytes, &mut self.pos, len)
    }

    fn read_u8(&mut self) -> Result<u8, CrdtCodecError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, CrdtCodecError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, CrdtCodecError> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_replica_id_with<N, F>(&mut self, decode_id: &mut F) -> Result<N, CrdtCodecError>
    where
        F: FnMut(&[u8], &mut usize) -> Result<N, CrdtCodecError>,
    {
        decode_id(self.bytes, &mut self.pos)
    }

    fn read_bytes_u32(&mut self) -> Result<Vec<u8>, CrdtCodecError> {
        let len = self.read_u32()? as usize;
        if len > MAX_CRDT_VALUE_BYTES {
            return Err(CrdtCodecError::LimitExceeded {
                len,
                max: MAX_CRDT_VALUE_BYTES,
            });
        }
        Ok(self.read_exact(len)?.to_vec())
    }

    fn read_gcounter_with<N: Copy + Ord, F>(
        &mut self,
        decode_id: &mut F,
    ) -> Result<GCounter<N>, CrdtCodecError>
    where
        F: FnMut(&[u8], &mut usize) -> Result<N, CrdtCodecError>,
    {
        let count = self.read_u32()? as usize;
        if count > MAX_CRDT_ENTRIES {
            return Err(CrdtCodecError::LimitExceeded {
                len: count,
                max: MAX_CRDT_ENTRIES,
            });
        }
        let mut counts = BTreeMap::new();
        for _ in 0..count {
            let node: N = self.read_replica_id_with(decode_id)?;
            let val = self.read_u64()?;
            let entry = counts.entry(node).or_insert(0);
            if val > *entry {
                *entry = val;
            }
        }
        Ok(GCounter { counts })
    }
}

/// Validates a raw CRDT wire discriminant byte into its [`CrdtKind`].
pub const fn validate_crdt_kind_tag(tag: u8) -> Result<CrdtKind, CrdtCodecError> {
    match tag {
        1 => Ok(CrdtKind::GCounter),
        2 => Ok(CrdtKind::PNCounter),
        3 => Ok(CrdtKind::LWWRegister),
        4 => Ok(CrdtKind::ORSet),
        5 => Ok(CrdtKind::LWWMap),
        other => Err(CrdtCodecError::InvalidTag {
            field: "crdt_kind",
            value: other,
        }),
    }
}

/// Decodes and strictly validates a binary [`CrdtData`] payload produced by
/// [`encode_crdt_data_with`] using an explicit replica-ID decoder closure.
pub fn decode_crdt_data_with<N, F>(
    bytes: &[u8],
    mut decode_id: F,
) -> Result<CrdtData<N>, CrdtCodecError>
where
    N: Copy + Ord,
    F: FnMut(&[u8], &mut usize) -> Result<N, CrdtCodecError>,
{
    let mut cur = CrdtCursor::new(bytes);
    let kind = validate_crdt_kind_tag(cur.read_u8()?)?;
    let data = match kind {
        CrdtKind::GCounter => CrdtData::GCounter(cur.read_gcounter_with(&mut decode_id)?),
        CrdtKind::PNCounter => {
            let pos = cur.read_gcounter_with(&mut decode_id)?;
            let neg = cur.read_gcounter_with(&mut decode_id)?;
            CrdtData::PNCounter(PNCounter { pos, neg })
        }
        CrdtKind::LWWRegister => {
            let timestamp = cur.read_u64()?;
            let writer: N = cur.read_replica_id_with(&mut decode_id)?;
            let reg = match cur.read_u8()? {
                0 => LWWRegister::new(),
                1 => LWWRegister {
                    value: Some(cur.read_bytes_u32()?),
                    timestamp,
                    writer: Some(writer),
                },
                other => {
                    return Err(CrdtCodecError::InvalidTag {
                        field: "lww_present",
                        value: other,
                    });
                }
            };
            CrdtData::LWWRegister(reg)
        }
        CrdtKind::ORSet => {
            let item_count = cur.read_u32()? as usize;
            if item_count > MAX_CRDT_ENTRIES {
                return Err(CrdtCodecError::LimitExceeded {
                    len: item_count,
                    max: MAX_CRDT_ENTRIES,
                });
            }
            let mut set = ORSet::new();
            let mut total_dots = 0usize;
            for _ in 0..item_count {
                let item = cur.read_bytes_u32()?;
                let dot_count = cur.read_u32()? as usize;
                total_dots = total_dots.saturating_add(dot_count);
                if total_dots > MAX_CRDT_ENTRIES {
                    return Err(CrdtCodecError::LimitExceeded {
                        len: total_dots,
                        max: MAX_CRDT_ENTRIES,
                    });
                }
                let mut item_dots = BTreeSet::new();
                for _ in 0..dot_count {
                    let node: N = cur.read_replica_id_with(&mut decode_id)?;
                    let seq = cur.read_u64()?;
                    let dot = (node, seq);
                    item_dots.insert(dot);
                    set.observe_dot(dot);
                }
                set.entries.entry(item).or_default().extend(item_dots);
            }
            let tomb_count = cur.read_u32()? as usize;
            total_dots = total_dots.saturating_add(tomb_count);
            if total_dots > MAX_CRDT_ENTRIES {
                return Err(CrdtCodecError::LimitExceeded {
                    len: total_dots,
                    max: MAX_CRDT_ENTRIES,
                });
            }
            for _ in 0..tomb_count {
                let node: N = cur.read_replica_id_with(&mut decode_id)?;
                let seq = cur.read_u64()?;
                let dot = (node, seq);
                set.tombstones.insert(dot);
                set.observe_dot(dot);
            }
            set.entries.retain(|_, dots| {
                dots.retain(|d| !set.tombstones.contains(d));
                !dots.is_empty()
            });
            CrdtData::ORSet(set)
        }
        CrdtKind::LWWMap => {
            let count = cur.read_u32()? as usize;
            if count > MAX_CRDT_ENTRIES {
                return Err(CrdtCodecError::LimitExceeded {
                    len: count,
                    max: MAX_CRDT_ENTRIES,
                });
            }
            let mut map = LWWMap::new();
            for _ in 0..count {
                let k = cur.read_bytes_u32()?;
                let timestamp = cur.read_u64()?;
                let writer: N = cur.read_replica_id_with(&mut decode_id)?;
                let reg = match cur.read_u8()? {
                    0 => LWWRegister::new(),
                    1 => LWWRegister {
                        value: Some(None),
                        timestamp,
                        writer: Some(writer),
                    },
                    2 => LWWRegister {
                        value: Some(Some(cur.read_bytes_u32()?)),
                        timestamp,
                        writer: Some(writer),
                    },
                    other => {
                        return Err(CrdtCodecError::InvalidTag {
                            field: "lww_map_state",
                            value: other,
                        });
                    }
                };
                map.entries.entry(k).or_default().merge(&reg);
            }
            CrdtData::LWWMap(map)
        }
    };

    if cur.remaining() != 0 {
        return Err(CrdtCodecError::TrailingBytes(cur.remaining()));
    }
    Ok(data)
}

/// Decodes and strictly validates a binary [`CrdtData`] payload produced by [`encode_crdt_data`].
pub fn decode_crdt_data<N: Copy + Ord + ReplicaIdCodec>(
    bytes: &[u8],
) -> Result<CrdtData<N>, CrdtCodecError> {
    decode_crdt_data_with(bytes, N::decode_replica_id)
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn kani_lww_register_semilattice_laws() {
        let mut a = LWWRegister::<u8, u32>::new();
        let mut b = LWWRegister::<u8, u32>::new();
        let mut c = LWWRegister::<u8, u32>::new();

        let ta: u64 = kani::any();
        let tb: u64 = kani::any();
        let tc: u64 = kani::any();
        let wa: u32 = kani::any();
        let wb: u32 = kani::any();
        let wc: u32 = kani::any();
        let va: u8 = kani::any();
        let vb: u8 = kani::any();
        let vc: u8 = kani::any();

        if kani::any() {
            a.set_at(wa, ta, va);
        }
        if kani::any() {
            b.set_at(wb, tb, vb);
        }
        if kani::any() {
            c.set_at(wc, tc, vc);
        }

        kani::assume((ta, wa) != (tb, wb) || va == vb);
        kani::assume((tb, wb) != (tc, wc) || vb == vc);
        kani::assume((ta, wa) != (tc, wc) || va == vc);

        let mut idem = a.clone();
        assert!(!idem.merge(&a));
        assert_eq!(idem, a);

        let mut ab = a.clone();
        ab.merge(&b);
        let mut ba = b.clone();
        ba.merge(&a);
        assert_eq!(ab, ba);

        let mut ab_c = ab;
        ab_c.merge(&c);
        let mut bc = b.clone();
        bc.merge(&c);
        let mut a_bc = a.clone();
        a_bc.merge(&bc);
        assert_eq!(ab_c, a_bc);
    }

    #[kani::proof]
    fn kani_validate_crdt_kind_tag_exhaustive() {
        let tag: u8 = kani::any();
        let res = validate_crdt_kind_tag(tag);
        assert_eq!(res.is_ok(), (1..=5).contains(&tag));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};
    use stateright::{Checker, Model, Property};

    struct SplitMix64(u64);

    impl SplitMix64 {
        const fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn fill_bytes(&mut self, buf: &mut [u8]) {
            for b in buf {
                *b = self.next_u64() as u8;
            }
        }
    }

    #[test]
    fn gcounter_and_pncounter_deltas_and_idempotence() {
        let mut a = GCounter::<u32>::new();
        let mut b = GCounter::<u32>::new();
        assert_eq!(a.increment(1, 0), GCounter::new());

        let da = a.increment(1, 7);
        let db = b.increment(2, 4);
        assert!(a.merge(&db));
        assert!(!a.merge(&db));
        assert!(b.merge(&da));
        assert_eq!(a, b);
        assert_eq!(a.value(), 11);
        assert_eq!(a.node_value(1), 7);
        assert_eq!(a.node_value(2), 4);
        assert_eq!(a.node_value(99), 0);

        let mut p1 = PNCounter::<u64>::new();
        let mut p2 = PNCounter::<u64>::new();
        let d1 = p1.increment(1, 10);
        let d2 = p2.decrement(2, 25);
        assert!(p1.merge(&d2));
        assert!(p2.merge(&d1));
        assert_eq!(p1, p2);
        assert_eq!(p1.value(), -15);
    }

    #[test]
    fn lww_register_tie_breaking_and_monotonic_set() {
        let mut r1 = LWWRegister::<&str, u32>::new();
        let mut r2 = LWWRegister::<&str, u32>::new();
        assert_eq!(r1.get(), None);
        assert_eq!(r1.writer(), None);
        assert!(!r1.merge(&r2));

        let d1 = r1.set_at(1, 10, "a");
        let d2 = r2.set_at(2, 10, "b");
        assert!(r1.merge(&d2));
        assert!(!r2.merge(&d1));
        assert_eq!(r1.get(), Some(&"b"));
        assert_eq!(r1.writer(), Some(2));
        assert_eq!(r1, r2);

        let d3 = r1.set(1, "c");
        assert_eq!(d3.timestamp(), 11);
        assert!(r2.merge(&d3));
        assert_eq!(r2.get(), Some(&"c"));
        assert_eq!(r2.writer(), Some(1));
    }

    #[test]
    fn orset_add_wins_and_causal_remove() {
        let mut r1 = ORSet::<u32, u32>::new();
        let mut r2 = ORSet::<u32, u32>::new();

        let add1 = r1.add(1, 42);
        assert!(r2.merge(&add1));
        let rm = r2.remove(&42);
        let concurrent_add = r1.add(1, 42);

        assert!(r1.merge(&rm));
        assert!(r2.merge(&concurrent_add));
        assert_eq!(r1, r2);
        assert!(r1.contains(&42));

        let rm_all = r1.remove(&42);
        assert!(r2.merge(&rm_all));
        assert!(!r2.contains(&42));
        assert!(r2.is_empty());
    }

    #[test]
    fn lww_map_put_remove_and_delta_merge() {
        let mut m1 = LWWMap::<&str, u32, u32>::new();
        let mut m2 = LWWMap::<&str, u32, u32>::new();

        let d1 = m1.put(1, "k1", 10);
        let d2 = m2.put_at(2, 1, "k1", 20);
        assert!(m1.merge(&d2));
        assert!(!m2.merge(&d1));
        assert_eq!(m1.get(&"k1"), Some(&20));

        let rm = m1.remove(1, "k1");
        assert!(m2.merge(&rm));
        assert_eq!(m2.get(&"k1"), None);
        assert!(m2.is_empty());
        assert_eq!(m2.raw_entries().len(), 1);
    }

    #[test]
    fn codec_round_trip_truncation_limits_and_hostile_fuzz() {
        let mut gc = GCounter::<u32>::new();
        gc.increment(1, 9);
        let mut pn = PNCounter::<u32>::new();
        pn.increment(1, 10);
        pn.decrement(2, 3);
        let mut reg = LWWRegister::<Vec<u8>, u32>::new();
        reg.set_at(3, 55, b"hello".to_vec());
        let unset_reg = LWWRegister::<Vec<u8>, u32>::new();
        let mut set = ORSet::<Vec<u8>, u32>::new();
        set.add(1, b"live".to_vec());
        set.add(2, b"gone".to_vec());
        set.remove(&b"gone".to_vec());
        let mut map = LWWMap::<Vec<u8>, Vec<u8>, u32>::new();
        map.put(1, b"a".to_vec(), b"1".to_vec());
        map.put(2, b"b".to_vec(), b"2".to_vec());
        map.remove(2, b"b".to_vec());

        let samples = vec![
            CrdtData::GCounter(gc),
            CrdtData::PNCounter(pn),
            CrdtData::LWWRegister(reg),
            CrdtData::LWWRegister(unset_reg),
            CrdtData::ORSet(set),
            CrdtData::LWWMap(map),
        ];

        for sample in &samples {
            let mut buf = Vec::new();
            encode_crdt_data(sample, &mut buf).unwrap();
            let decoded: CrdtData<u32> = decode_crdt_data(&buf).unwrap();
            assert_eq!(&decoded, sample);

            // Every truncated prefix must fail cleanly.
            for cut in 0..buf.len() {
                assert!(decode_crdt_data::<u32>(&buf[..cut]).is_err());
            }
            // Trailing byte must fail cleanly.
            let mut trailing = buf.clone();
            trailing.push(0);
            assert_eq!(
                decode_crdt_data::<u32>(&trailing),
                Err(CrdtCodecError::TrailingBytes(1))
            );
        }

        // Allocation bomb rejected prior to allocation.
        let mut bomb = vec![1u8];
        bomb.extend_from_slice(&((MAX_CRDT_ENTRIES + 1) as u32).to_le_bytes());
        assert_eq!(
            decode_crdt_data::<u32>(&bomb),
            Err(CrdtCodecError::LimitExceeded {
                len: MAX_CRDT_ENTRIES + 1,
                max: MAX_CRDT_ENTRIES,
            })
        );

        // Hostile random byte fuzzing across u32, u64, and [u8; 16] codecs.
        let mut rng = SplitMix64::new(0xC2D7_F022);
        for _ in 0..20_000 {
            let len = (rng.next_u64() as usize) % 128;
            let mut raw = vec![0u8; len];
            rng.fill_bytes(&mut raw);
            let _ = decode_crdt_data::<u32>(&raw);
            let _ = decode_crdt_data::<u64>(&raw);
            let _ = decode_crdt_data::<[u8; 16]>(&raw);
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct ReplicaCrdtWrap {
        gc: GCounter<u32>,
        pn: PNCounter<u32>,
        orset: ORSet<u8, u32>,
        map: LWWMap<u8, u16, u32>,
    }

    impl ReplicaCrdtWrap {
        const fn empty() -> Self {
            Self {
                gc: GCounter::new(),
                pn: PNCounter::new(),
                orset: ORSet::new(),
                map: LWWMap::new(),
            }
        }

        fn merge_from(&mut self, other: &Self) -> bool {
            let a = self.gc.merge(&other.gc);
            let b = self.pn.merge(&other.pn);
            let c = self.orset.merge(&other.orset);
            let d = self.map.merge(&other.map);
            a || b || c || d
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct CrdtClusterState {
        replicas: [ReplicaCrdtWrap; 3],
        deltas_in_flight: BTreeMap<(usize, u8), ReplicaCrdtWrap>,
        ops_done: [bool; 4],
        op2_observed_both: bool,
        anti_entropy_done: bool,
        idempotence_ok: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum CrdtModelAction {
        Op0Replica0Writes,
        Op1Replica1Writes,
        Op2Replica2RemovesAfterSeeing,
        Op3Replica0ConcurrentReAdd,
        DeliverDelta(usize, u8),
        DropDelta(usize, u8),
        RunAntiEntropy,
    }

    struct CrdtConvergenceModel;

    impl Model for CrdtConvergenceModel {
        type State = CrdtClusterState;
        type Action = CrdtModelAction;

        fn init_states(&self) -> Vec<Self::State> {
            let empty = ReplicaCrdtWrap::empty();
            vec![CrdtClusterState {
                replicas: [empty.clone(), empty.clone(), empty],
                deltas_in_flight: BTreeMap::new(),
                ops_done: [false; 4],
                op2_observed_both: false,
                anti_entropy_done: false,
                idempotence_ok: true,
            }]
        }

        fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
            if !state.ops_done[0] {
                actions.push(CrdtModelAction::Op0Replica0Writes);
            }
            if !state.ops_done[1] {
                actions.push(CrdtModelAction::Op1Replica1Writes);
            }
            if !state.ops_done[2] && state.replicas[2].orset.contains(&1) {
                actions.push(CrdtModelAction::Op2Replica2RemovesAfterSeeing);
            }
            if !state.ops_done[3] && state.ops_done[0] {
                actions.push(CrdtModelAction::Op3Replica0ConcurrentReAdd);
            }
            for &(dst, op_id) in state.deltas_in_flight.keys() {
                actions.push(CrdtModelAction::DeliverDelta(dst, op_id));
                actions.push(CrdtModelAction::DropDelta(dst, op_id));
            }
            if state.ops_done.iter().all(|&b| b)
                && state.deltas_in_flight.is_empty()
                && !state.anti_entropy_done
            {
                actions.push(CrdtModelAction::RunAntiEntropy);
            }
        }

        fn next_state(&self, last: &Self::State, action: Self::Action) -> Option<Self::State> {
            let mut next = last.clone();
            match action {
                CrdtModelAction::Op0Replica0Writes => {
                    next.ops_done[0] = true;
                    let delta = ReplicaCrdtWrap {
                        gc: next.replicas[0].gc.increment(1, 5),
                        pn: next.replicas[0].pn.increment(1, 10),
                        orset: next.replicas[0].orset.add(1, 1),
                        map: next.replicas[0].map.put_at(1, 10, 1, 100),
                    };
                    for dst in [1usize, 2] {
                        next.deltas_in_flight.insert((dst, 0), delta.clone());
                    }
                }
                CrdtModelAction::Op1Replica1Writes => {
                    next.ops_done[1] = true;
                    let delta = ReplicaCrdtWrap {
                        gc: next.replicas[1].gc.increment(2, 3),
                        pn: next.replicas[1].pn.decrement(2, 4),
                        orset: ORSet::new(),
                        map: next.replicas[1].map.put_at(2, 10, 1, 200),
                    };
                    for dst in [0usize, 2] {
                        next.deltas_in_flight.insert((dst, 1), delta.clone());
                    }
                }
                CrdtModelAction::Op2Replica2RemovesAfterSeeing => {
                    next.ops_done[2] = true;
                    next.op2_observed_both = next.replicas[2]
                        .orset
                        .active_entries()
                        .get(&1)
                        .is_some_and(|dots| dots.contains(&(1, 1)) && dots.contains(&(1, 2)));
                    let mut delta = ReplicaCrdtWrap::empty();
                    delta.orset = next.replicas[2].orset.remove(&1);
                    for dst in [0usize, 1] {
                        next.deltas_in_flight.insert((dst, 2), delta.clone());
                    }
                }
                CrdtModelAction::Op3Replica0ConcurrentReAdd => {
                    next.ops_done[3] = true;
                    let mut delta = ReplicaCrdtWrap::empty();
                    delta.orset = next.replicas[0].orset.add(1, 1);
                    for dst in [1usize, 2] {
                        next.deltas_in_flight.insert((dst, 3), delta.clone());
                    }
                }
                CrdtModelAction::DeliverDelta(dst, op_id) => {
                    let delta = next.deltas_in_flight.remove(&(dst, op_id))?;
                    let _ = next.replicas[dst].merge_from(&delta);
                    if next.replicas[dst].merge_from(&delta) {
                        next.idempotence_ok = false;
                    }
                }
                CrdtModelAction::DropDelta(dst, op_id) => {
                    next.deltas_in_flight.remove(&(dst, op_id));
                }
                CrdtModelAction::RunAntiEntropy => {
                    next.anti_entropy_done = true;
                    for _ in 0..2 {
                        for src in 0..3 {
                            let snap = next.replicas[src].clone();
                            for (dst, replica) in next.replicas.iter_mut().enumerate() {
                                if src != dst {
                                    let _ = replica.merge_from(&snap);
                                }
                            }
                        }
                    }
                }
            }
            Some(next)
        }

        fn properties(&self) -> Vec<Property<Self>> {
            vec![
                Property::<Self>::always("delta merge is strictly idempotent", |_, s| {
                    s.idempotence_ok
                }),
                Property::<Self>::always(
                    "Strong Eventual Consistency and exact OR-Set causal semantics",
                    |_, s| {
                        if !s.anti_entropy_done {
                            return true;
                        }
                        let r0 = &s.replicas[0];
                        let r1 = &s.replicas[1];
                        let r2 = &s.replicas[2];
                        r0 == r1
                            && r1 == r2
                            && r0.gc.value() == 8
                            && r0.pn.value() == 6
                            && r0.orset.contains(&1) == !s.op2_observed_both
                            && r0.map.get(&1) == Some(&200)
                    },
                ),
                Property::<Self>::sometimes(
                    "concurrent or unobserved add wins over remove (add-wins ORSet)",
                    |_, s| {
                        s.anti_entropy_done
                            && !s.op2_observed_both
                            && s.replicas[0].orset.contains(&1)
                    },
                ),
                Property::<Self>::sometimes(
                    "causal remove after observing both dots deletes cleanly",
                    |_, s| {
                        s.anti_entropy_done
                            && s.op2_observed_both
                            && !s.replicas[0].orset.contains(&1)
                    },
                ),
            ]
        }
    }

    #[test]
    fn stateright_crdt_multi_replica_delta_convergence() {
        CrdtConvergenceModel
            .checker()
            .threads(4)
            .spawn_bfs()
            .join()
            .assert_properties();
    }
}
