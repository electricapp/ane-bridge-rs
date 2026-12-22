//! Emitter for Apple MIL programs targeting the Neural Engine.
//!
//! MIL text is the input contract of `ane-bridge`: there is no converter, so a
//! DSP graph has to be written out directly. This module builds one
//! statement-at-a-time in SSA form and pairs it with a [`BlobWriter`] holding
//! the weight payloads.
//!
//! Constraints this emitter is built around, all of them learned from Apple's
//! shipped models and from `_ANECompiler`'s behaviour:
//!
//! * **fp16 compute only.** Any op but `cast` on an fp32 or int32 tensor is
//!   rejected with `CompilationFailure`, even a `reshape`. fp32 is fine at the
//!   function boundary as long as it is `cast` immediately.
//! * **Static shapes only.** Any `?` dimension yields `InvalidMILProgram`.
//! * **Rank 4 `[N, C, H, W]`.** The framework canonicalizes the I/O schema to
//!   NCHW regardless of the rank declared here, so a 1-D signal is idiomatically
//!   carried as `[1, C, 1, W]`.
//! * **The graph must be ANE-eligible.** A purely elementwise program can be
//!   left on the CPU and refused at load, so anchor a graph with a `conv`,
//!   `linear` or `matmul`.
//! * **`buildInfo` must stay on one line** — the framework's parser rejects a
//!   line break inside it.
//! * The compile cache is keyed on a content hash of the MIL text and the
//!   weights, so a program recompiles exactly when either changes.
//!
//! Because [`Val`] carries a static shape, the emitter can price a program
//! before it is dispatched: see [`Graph::traffic`]. Elementwise ops do not fuse
//! here, so a graph's runtime is essentially the bytes its intermediates move,
//! which makes it possible to compare two formulations without building
//! either.

use crate::weights::{BlobOffset, BlobWriter};
use core::fmt::Write as _;
use core::sync::atomic::{AtomicU64, Ordering};
use half::f16;
use std::path::Path;

/// Element type of a MIL tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// IEEE binary16 — the only type the ANE computes in.
    Fp16,
    /// IEEE binary32 — boundary use only.
    Fp32,
    /// Signed 32-bit integer — shapes, axes and other attributes.
    Int32,
}

impl Dtype {
    /// The spelling used in MIL text.
    #[must_use]
    pub const fn mil(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Fp32 => "fp32",
            Self::Int32 => "int32",
        }
    }
}

/// A value in the program: an SSA name plus its static type.
///
/// It belongs to the [`Graph`] that made it. SSA names repeat across graphs, so
/// using it in another one would silently read an unrelated tensor; every op
/// panics instead.
#[derive(Clone, Debug)]
pub struct Val {
    /// The graph this value belongs to.
    graph: u64,
    /// SSA name this value is bound to.
    name: String,
    /// Element type.
    dtype: Dtype,
    /// Static shape, in MIL's declared order.
    shape: Vec<i64>,
}

impl Val {
    /// The SSA name this value is bound to.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The element type.
    #[must_use]
    pub const fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// The static shape.
    #[must_use]
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    /// Total element count.
    #[must_use]
    pub fn numel(&self) -> i64 {
        self.shape.iter().product()
    }

    /// The MIL type annotation, e.g. `tensor<fp16, [1, 2, 1, 16]>`.
    #[must_use]
    fn ty(&self) -> String {
        format!("tensor<{}, [{}]>", self.dtype.mil(), join(&self.shape))
    }
}

/// Widest convolution kernel the framework compiles. `KW >= 16` fails.
pub const MAX_CONV_KERNEL: i64 = 15;

/// fp16 elements in the 64-byte unit that rows are padded to.
///
/// Any width works. One that is a multiple of this makes a boundary tensor
/// dense in its surface, so a zero-copy buffer needs no per-row strides; for
/// any other, follow `ane_bridge::TensorLayout`.
pub const WIDTH_ALIGN: i64 = 32;

/// Explicit padding for a convolution, in `[top, bottom, left, right]` order.
pub type Pad = [i64; 4];

/// Geometry of a convolution.
#[derive(Clone, Copy, Debug)]
pub struct ConvOpts {
    /// `[stride_h, stride_w]`.
    pub strides: [i64; 2],
    /// `[dilation_h, dilation_w]`.
    pub dilations: [i64; 2],
    /// `[top, bottom, left, right]`.
    pub pad: Pad,
    /// Number of convolution groups. `groups == channels` is depthwise.
    pub groups: i64,
}

impl Default for ConvOpts {
    fn default() -> Self {
        Self {
            strides: [1, 1],
            dilations: [1, 1],
            pad: [0, 0, 0, 0],
            groups: 1,
        }
    }
}

impl ConvOpts {
    /// A 1-D convolution along `W` with the given left/right padding.
    #[must_use]
    pub const fn conv1d(pad_left: i64, pad_right: i64) -> Self {
        Self {
            strides: [1, 1],
            dilations: [1, 1],
            pad: [0, 0, pad_left, pad_right],
            groups: 1,
        }
    }

    /// Decimate along `W` by `factor`, padding on the left for a causal FIR of
    /// `taps` length.
    ///
    /// `groups` must be more than 1 when `factor` is: see [`Graph::conv`].
    #[must_use]
    pub const fn decimating_fir(taps: i64, factor: i64, groups: i64) -> Self {
        Self {
            strides: [1, factor],
            dilations: [1, 1],
            pad: [0, 0, taps.saturating_sub(1), 0],
            groups,
        }
    }
}

/// One emitted op: what it produced, and what it read to do so.
///
/// Kept alongside the statement text purely so [`Graph::traffic`] can price the
/// program without dispatching it.
struct Op {
    /// SSA name of the result.
    result: String,
    /// SSA names of the tensor operands, one entry per use.
    ///
    /// For reachability, not for pricing: an operand appears here whether the
    /// op reads all of it or part of it.
    reads: Vec<String>,
    /// Bytes actually pulled in from those operands.
    ///
    /// Usually every operand in full, but an op that touches only part of what
    /// it names moves what it takes rather than what it points at — a slice
    /// reaching one head out of a resident KV ring reads that head, not the
    /// ring.
    read_bytes: usize,
}

/// Bytes a program moves per dispatch.
///
/// The ANE does not fuse elementwise ops: each writes its whole result and the
/// next reads it back, and runtime tracks those bytes rather than the
/// arithmetic between them.
///
/// **These are not necessarily main-memory bytes.** Activations stay in on-chip
/// SRAM while they fit and stream to DRAM once they do not, which is a cliff
/// rather than a slope — an elementwise op over a 0.82 MB tensor moves its
/// bytes at ~200 GB/s, the same op over a 6.55 MB tensor at ~106 GB/s. A byte
/// count alone therefore does not give a time; divide it by the bandwidth that
/// applies at the tensor size in question, and add the per-dispatch floor
/// (~60 us on an M5) separately. A fit across graphs at ~1.6 MB gives a tighter
/// `50 us + total / 136 GB/s`. Both over-predict badly for a graph dense enough
/// to be compute-bound — a `1x1` convolution over many channels is `O(C^2)`
/// work for `O(C)` output.
///
/// [`Traffic::total`] against the compulsory traffic — input read once, output
/// written once — gives the materialization factor, a property of how the
/// algorithm is expressed rather than of the code.
///
/// This over-counts one case: a `mul` or `add` against a scalar constant folds
/// into the preceding convolution's weights and bias and is free.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Traffic {
    /// Bytes of op results written.
    pub written: usize,
    /// Bytes read by ops, counted once per use. Includes weights, which are
    /// re-read on every dispatch.
    pub read: usize,
    /// Ops emitted, not counting attribute and weight constants.
    pub ops: usize,
}

impl Traffic {
    /// Bytes crossing the memory interface per dispatch.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.written.saturating_add(self.read)
    }
}

/// A MIL program under construction.
pub struct Graph {
    /// Tells this graph's values from those of any other in the process.
    id: u64,
    /// Caller's tag, written to `buildInfo` and so part of the cache key.
    nonce: String,
    /// Declared function parameters, in order.
    params: Vec<Val>,
    /// Emitted statements, in order.
    stmts: Vec<String>,
    /// Structure behind `stmts`, for [`Graph::traffic`].
    ops: Vec<Op>,
    /// Byte size of every named tensor: parameters, weights and op results.
    sizes: std::collections::HashMap<String, usize>,
    /// Weight payloads referenced by `BLOBFILE` consts.
    blob: BlobWriter,
    /// Monotonic counter backing SSA name generation.
    next_id: usize,
    /// Every name the program has minted or been given, so no two collide.
    taken: std::collections::HashSet<String>,
    /// Set by [`Graph::raw_stmt`], whose reads are opaque to the dead-op check.
    has_raw_stmts: bool,
}

impl core::fmt::Debug for Graph {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Graph")
            .field("nonce", &self.nonce)
            .field("params", &self.params.len())
            .field("stmts", &self.stmts.len())
            .field("blobs", &self.blob.len())
            .finish_non_exhaustive()
    }
}

/// Join a shape into the comma-separated form MIL uses.
fn join(dims: &[i64]) -> String {
    dims.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Escape a string for a MIL `string("...")` literal.
///
/// The emitter mints most of its own strings, but the nonce and parameter
/// names come from the caller, and a stray quote there would close the literal
/// early and produce a program that fails to parse a long way from its cause.
fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

/// Whether `s` is usable as a bare MIL identifier.
///
/// Unlike a string literal, an identifier cannot be escaped — it appears
/// unquoted on the left of an assignment and in every operand list — so a name
/// that is not one has to be rejected outright.
fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The four NCHW dimensions of `v`.
///
/// Returning an array rather than reading `shape[i]` leaves the rank check as
/// the only place rank can go wrong.
///
/// # Panics
/// Panics unless `v` is rank 4.
fn nchw(what: &str, v: &Val) -> [i64; 4] {
    let mut dims = [1i64; 4];
    assert_eq!(
        v.shape.len(),
        dims.len(),
        "{what} must be rank 4 NCHW, got {:?}",
        v.shape
    );
    for (slot, &d) in dims.iter_mut().zip(&v.shape) {
        *slot = d;
    }
    dims
}

/// Panic unless a convolution is one the ANE will run, and run at speed.
///
/// Returns the dimensions it checked, as `(input, weight)`, so the caller
/// computes the output geometry from values that have already been validated.
fn check_conv(x: &Val, weight: &Val, opts: ConvOpts) -> ([i64; 4], [i64; 4]) {
    let x_dims = nchw("conv: input", x);
    let w_dims = nchw("conv: weight", weight);
    let [_, c_in, _, _] = x_dims;
    let [c_out, w_in, _, kw] = w_dims;
    assert!(
        opts.groups > 0,
        "conv: groups must be positive, got {}",
        opts.groups
    );
    assert!(
        opts.strides.iter().all(|&s| s > 0) && opts.dilations.iter().all(|&d| d > 0),
        "conv: strides {:?} and dilations {:?} must be positive",
        opts.strides,
        opts.dilations
    );
    assert!(
        kw <= MAX_CONV_KERNEL,
        "conv: the ANE rejects kernels wider than {MAX_CONV_KERNEL}, got {kw}"
    );
    // Measured at ~45 GB/s against ~110 for everything else. Slicing to the
    // stride and convolving unstrided produces the same output.
    let [_, stride_w] = opts.strides;
    assert!(
        stride_w == 1 || opts.groups > 1,
        "conv: a strided dense convolution runs at a fraction of the \
         machine's bandwidth; slice to the stride and convolve unstrided, \
         or group the convolution"
    );

    // The grouping rule is where a depthwise bank goes wrong quietly: a
    // weight shaped [C, C, 1, K] with groups = C compiles as something
    // else entirely rather than as C independent FIRs.
    assert_eq!(
        c_in.checked_rem(opts.groups),
        Some(0),
        "conv: {c_in} input channels do not divide into {} groups",
        opts.groups
    );
    assert_eq!(
        c_out.checked_rem(opts.groups),
        Some(0),
        "conv: {c_out} output channels do not divide into {} groups",
        opts.groups
    );
    let per_group = c_in.checked_div(opts.groups);
    assert_eq!(
        Some(w_in),
        per_group,
        "conv: weight expects {w_in} input channels per group, but {c_in} channels \
         in {} groups gives {per_group:?}",
        opts.groups
    );

    (x_dims, w_dims)
}

/// A matmul operand's batch dimensions and its trailing `[rows, cols]`.
///
/// # Panics
/// Panics unless `v` is rank 2 or higher.
fn mat_dims<'val>(what: &str, v: &'val Val) -> (&'val [i64], [i64; 2]) {
    let mut last = [1i64; 2];
    assert!(
        v.shape.len() >= last.len(),
        "{what}: operands must be rank >= 2, got {:?}",
        v.shape
    );
    let (batch, tail) = v.shape.split_at(v.shape.len().saturating_sub(last.len()));
    for (slot, &d) in last.iter_mut().zip(tail) {
        *slot = d;
    }
    (batch, last)
}

/// Output extent of a convolution along one axis.
///
/// The kernel's dilated span is subtracted from the padded input, and what is
/// left is stepped over by `stride`. A kernel that does not fit even once gives
/// 0, which [`Graph::conv`] rejects.
fn conv_extent(
    extent: i64,
    pad_lo: i64,
    pad_hi: i64,
    dilation: i64,
    kernel: i64,
    stride: i64,
) -> i64 {
    let span = dilation
        .saturating_mul(kernel.saturating_sub(1))
        .saturating_add(1);
    let room = extent
        .saturating_add(pad_lo)
        .saturating_add(pad_hi)
        .saturating_sub(span);
    // Checked before dividing: -11 / 16 rounds to 0, not below it.
    if room < 0 {
        return 0;
    }
    room.checked_div(stride).unwrap_or(0).saturating_add(1)
}

/// Resolve a MIL axis index, where a negative counts back from the end.
///
/// # Panics
/// Panics if `axis` names no dimension of `shape`.
fn axis_index(what: &str, shape: &[i64], axis: i64) -> usize {
    let rank = i64::try_from(shape.len()).unwrap_or(i64::MAX);
    let resolved = if axis < 0 {
        rank.saturating_add(axis)
    } else {
        axis
    };
    assert!(
        0 <= resolved && resolved < rank,
        "{what}: axis {axis} is outside a rank-{rank} tensor"
    );
    usize::try_from(resolved).unwrap_or(0)
}

/// How a normalization reduces, and the affine it applies afterwards.
///
/// The three travel together because they constrain each other: `gamma` and
/// `beta` have to be shaped like the extents of exactly the axes being reduced.
#[derive(Clone, Copy, Debug)]
pub struct Norm<'val> {
    /// Axes to compute the mean and variance over. Negatives count from the end.
    pub axes: &'val [i64],
    /// Per-element scale, shaped like the extents of `axes`.
    pub gamma: &'val Val,
    /// Per-element shift, shaped like `gamma`.
    pub beta: &'val Val,
    /// Added to the variance before the reciprocal square root.
    pub epsilon: f32,
}

impl<'val> Norm<'val> {
    /// Normalize each spatial position over the channel axis of an NCHW tensor.
    ///
    /// This is what a transformer's `LayerNorm` becomes once its activations
    /// are carried as `[N, C, H, W]` with the model dimension in `C`.
    #[must_use]
    pub const fn channels(gamma: &'val Val, beta: &'val Val) -> Self {
        Self {
            axes: &[1],
            gamma,
            beta,
            epsilon: 1e-5,
        }
    }

    /// Panic unless this normalization is well formed for `x`.
    fn check(&self, x: &Val) {
        assert!(!self.axes.is_empty(), "layer_norm: needs at least one axis");
        assert!(
            f16::from_f32(self.epsilon) > f16::ZERO,
            "layer_norm: epsilon {} must be positive after rounding to fp16, or \
             the reciprocal square root of a zero variance is infinite",
            self.epsilon
        );
        let mut extents: Vec<i64> = Vec::with_capacity(self.axes.len());
        let mut seen: Vec<usize> = Vec::with_capacity(self.axes.len());
        for &axis in self.axes {
            let d = axis_index("layer_norm", &x.shape, axis);
            assert!(!seen.contains(&d), "layer_norm: axis {axis} is repeated");
            seen.push(d);
            extents.push(x.shape.get(d).copied().unwrap_or(0));
        }
        for (what, v) in [("gamma", self.gamma), ("beta", self.beta)] {
            assert_eq!(
                v.shape, extents,
                "layer_norm: {what} {:?} is shaped {:?}, but normalizing axes \
                 {:?} of {:?} needs {extents:?}",
                v.name, v.shape, self.axes, x.shape
            );
        }
    }
}

impl Graph {
    /// Start an empty program.
    ///
    /// `nonce` is written into the program, where it does one thing: it is part
    /// of the key `aned` caches compiled programs under. Use a fixed string.
    /// The MIL and the weights are part of that key too, so different programs
    /// never collide, and a nonce that changes per run recompiles every time.
    #[must_use]
    pub fn new<N: Into<String>>(nonce: N) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            nonce: nonce.into(),
            params: Vec::new(),
            stmts: Vec::new(),
            ops: Vec::new(),
            sizes: std::collections::HashMap::new(),
            blob: BlobWriter::new(),
            next_id: 0,
            taken: std::collections::HashSet::new(),
            has_raw_stmts: false,
        }
    }

    /// Mint an SSA name with the given prefix that nothing else in the program
    /// holds.
    ///
    /// Callers can supply their own names — [`Graph::input`] and
    /// [`Graph::rename`] both take one — so a minted name skips past anything
    /// already taken rather than assuming the counter alone keeps it unique.
    fn fresh(&mut self, prefix: &str) -> String {
        loop {
            let id = self.next_id;
            self.next_id = self.next_id.saturating_add(1);
            let name = format!("{prefix}_{id}");
            if self.taken.insert(name.clone()) {
                return name;
            }
        }
    }

    /// A new value of this graph, under a minted name.
    fn mint(&mut self, prefix: &str, dtype: Dtype, shape: Vec<i64>) -> Val {
        Val {
            graph: self.id,
            name: self.fresh(prefix),
            dtype,
            shape,
        }
    }

    /// Panic unless this graph made every one of `vals`.
    fn check_owned(&self, op: &str, vals: &[&Val]) {
        for v in vals {
            assert!(
                v.graph == self.id,
                "{op}: {:?} belongs to another graph",
                v.name
            );
        }
    }

    /// Panic unless every operand is an fp16 value of this graph, which is all
    /// that any op other than `cast` can take.
    fn check_operands(&self, op: &str, operands: &[&Val]) {
        self.check_owned(op, operands);
        for v in operands {
            assert!(
                v.dtype == Dtype::Fp16,
                "{op}: {:?} is {:?}, but the ANE computes in fp16 only; insert a cast",
                v.name,
                v.dtype
            );
        }
    }

    /// Record a tensor's size so traffic through it can be priced later.
    fn size_of(&mut self, v: &Val) {
        let bytes: usize = match v.dtype {
            Dtype::Fp16 => 2,
            Dtype::Fp32 | Dtype::Int32 => 4,
        };
        // A shape too large to count in bytes is priced at the maximum rather
        // than wrapping, so an absurd graph reads as absurd instead of cheap.
        let elems = usize::try_from(v.numel().max(1)).unwrap_or(usize::MAX);
        self.sizes
            .insert(v.name.clone(), elems.saturating_mul(bytes));
    }

    /// Record an emitted op and the tensors it reads.
    fn note(&mut self, out: &Val, reads: &[&Val]) {
        let bytes = reads
            .iter()
            .map(|v| self.sizes.get(&v.name).copied().unwrap_or(0))
            .fold(0usize, usize::saturating_add);
        self.note_reading(out, reads, bytes);
    }

    /// Record an op that moves `bytes` rather than the whole of its operands.
    ///
    /// A slice is the case that matters: naming a resident buffer is not the
    /// same as reading it, and charging one would put a program's cost an
    /// order of magnitude above what the hardware actually moves.
    fn note_reading(&mut self, out: &Val, reads: &[&Val], bytes: usize) {
        self.size_of(out);
        self.ops.push(Op {
            result: out.name.clone(),
            reads: reads.iter().map(|v| v.name.clone()).collect(),
            read_bytes: bytes,
        });
    }

    /// Bytes this program moves through memory in one dispatch.
    ///
    /// Elementwise ops do not fuse: each writes its whole result and the next
    /// reads it back. Whether those bytes reach DRAM or stay in on-chip SRAM
    /// depends on tensor size; see [`Traffic`]. So the cost of a graph is essentially the sum of
    /// its intermediate tensors, and this counts them — every op's output
    /// written once, every operand read once per use, weights included, since
    /// those are re-read on every dispatch too.
    ///
    /// Attribute constants (strides, axes, pad vectors) are not counted; they
    /// are a handful of bytes folded into the lowered program.
    ///
    /// Measured against a dispatch's wall time this gives achieved bandwidth,
    /// which is the honest denominator for "how close to the machine are we" —
    /// as opposed to comparing against the compulsory traffic, which measures
    /// the algorithm rather than the implementation.
    #[must_use]
    pub fn traffic(&self) -> Traffic {
        let mut t = Traffic {
            ops: self.ops.len(),
            ..Traffic::default()
        };
        for op in &self.ops {
            t.written = t
                .written
                .saturating_add(self.sizes.get(&op.result).copied().unwrap_or(0));
            t.read = t.read.saturating_add(op.read_bytes);
        }
        t
    }

    /// Declare a function parameter.
    ///
    /// The name reaches the framework as the port name, and ports are resolved
    /// by name rather than by position, so it has to be both a legal MIL
    /// identifier and unique within the program.
    ///
    /// # Panics
    /// Panics if `name` is not a bare identifier, collides with a name already
    /// in the program, or if `shape` is empty or has a non-positive dimension. A
    /// dynamic dimension is not expressible: the framework rejects the program.
    pub fn input(&mut self, name: &str, dtype: Dtype, shape: &[i64]) -> Val {
        assert!(is_ident(name), "input: {name:?} is not a MIL identifier");
        assert!(
            self.taken.insert(name.to_owned()),
            "input: {name:?} already names a value in this program"
        );
        assert!(
            !shape.is_empty() && shape.iter().all(|&d| d > 0),
            "input {name:?}: every dimension must be static and positive, got {shape:?}"
        );
        let v = Val {
            graph: self.id,
            name: name.to_owned(),
            dtype,
            shape: shape.to_vec(),
        };
        self.size_of(&v);
        self.params.push(v.clone());
        v
    }

    /// Emit a raw statement. Escape hatch for ops without a helper.
    ///
    /// Its operands are invisible to [`Graph::traffic`] and disable the
    /// dead-op check in [`Graph::finish`].
    pub fn raw_stmt<S: Into<String>>(&mut self, stmt: S) {
        self.stmts.push(stmt.into());
        self.has_raw_stmts = true;
    }

    /// Emit an op the builder has no helper for and get back a typed [`Val`]
    /// that builder ops can consume.
    ///
    /// `emit` receives the minted SSA name of the result and returns the MIL
    /// text: any attribute `const` statements it needs (named from the result
    /// name so they stay unique) followed by the op statement binding the
    /// result, typed `dtype`/`shape`. Unlike [`Graph::raw_stmt`], the op is
    /// recorded with its tensor operands `reads`, so [`Graph::traffic`] prices
    /// it and the dead-op check in [`Graph::finish`] still applies.
    pub fn raw_op<F: FnOnce(&str) -> String>(
        &mut self,
        prefix: &str,
        dtype: Dtype,
        shape: &[i64],
        reads: &[&Val],
        emit: F,
    ) -> Val {
        self.check_owned(prefix, reads);
        let out = self.mint(prefix, dtype, shape.to_vec());
        self.stmts.push(emit(&out.name));
        self.note(&out, reads);
        out
    }

    /// Panic if any emitted op's result is unreachable from `outputs`.
    ///
    /// The framework compiles dead subgraphs rather than pruning them, and
    /// fails outright on some of them, so an unused op is a bug either way.
    fn assert_no_dead_ops(&self, outputs: &[&Val]) {
        if self.has_raw_stmts {
            return;
        }
        let mut live: std::collections::HashSet<&str> =
            outputs.iter().map(|v| v.name.as_str()).collect();
        for op in self.ops.iter().rev() {
            if live.contains(op.result.as_str()) {
                live.extend(op.reads.iter().map(String::as_str));
            }
        }
        for op in &self.ops {
            assert!(
                live.contains(op.result.as_str()),
                "finish: {:?} is not reachable from any output; the framework \
                 compiles dead subgraphs rather than pruning them",
                op.result
            );
        }
    }

    // ---------------------------------------------------------------- consts

    /// A scalar `int32` attribute constant.
    fn const_i32(&mut self, value: i64) -> String {
        let n = self.fresh("ci");
        self.stmts.push(format!(
            "int32 {n} = const()[name = string(\"{n}\"), val = int32({value})];"
        ));
        n
    }

    /// A scalar attribute constant of the given numeric type.
    ///
    /// MIL types an op's scalar attributes by the tensor they apply to, so
    /// this takes the dtype from the operand rather than picking one.
    fn const_scalar(&mut self, dtype: Dtype, value: f32) -> String {
        let n = self.fresh("ck");
        let ty = dtype.mil();
        self.stmts.push(format!(
            "{ty} {n} = const()[name = string(\"{n}\"), val = {ty}({value:?})];"
        ));
        n
    }

    /// A scalar `bool` attribute constant.
    fn const_bool(&mut self, value: bool) -> String {
        let n = self.fresh("cb");
        self.stmts.push(format!(
            "bool {n} = const()[name = string(\"{n}\"), val = bool({value})];"
        ));
        n
    }

    /// A scalar `string` attribute constant.
    fn const_str(&mut self, value: &str) -> String {
        let n = self.fresh("cs");
        let escaped = escape(value);
        self.stmts.push(format!(
            "string {n} = const()[name = string(\"{n}\"), val = string(\"{escaped}\")];"
        ));
        n
    }

    /// A small inline `int32` vector constant (strides, pads, axes).
    fn const_i32_vec(&mut self, values: &[i64]) -> String {
        let n = self.fresh("cv");
        let len = values.len();
        self.stmts.push(format!(
            "tensor<int32, [{len}]> {n} = const()[name = string(\"{n}\"), val = tensor<int32, [{len}]>([{}])];",
            join(values)
        ));
        n
    }

    /// A scalar fp16 constant, usable as a broadcast operand.
    ///
    /// # Panics
    /// Panics if `value` is not finite in fp16, whose largest value is 65504.
    pub fn scalar_fp16(&mut self, value: f32) -> Val {
        assert!(
            f16::from_f32(value).is_finite(),
            "scalar_fp16: {value} is not finite in fp16"
        );
        let n = self.fresh("k");
        self.stmts.push(format!(
            "fp16 {n} = const()[name = string(\"{n}\"), val = fp16({value:?})];"
        ));
        let v = Val {
            graph: self.id,
            name: n,
            dtype: Dtype::Fp16,
            shape: vec![],
        };
        self.size_of(&v);
        v
    }

    /// An fp16 weight tensor stored in the weights blob.
    ///
    /// `data` is in C order and must have exactly `shape.iter().product()`
    /// elements.
    ///
    /// # Panics
    /// Panics if `data`'s length does not match `shape`, or if a finite element
    /// is too large for fp16.
    pub fn weight_fp16(&mut self, shape: &[i64], data: &[f32]) -> Val {
        let expect = usize::try_from(shape.iter().product::<i64>()).unwrap_or(usize::MAX);
        assert_eq!(
            data.len(),
            expect,
            "weight_fp16: shape {shape:?} needs {expect} elements, got {}",
            data.len()
        );
        let BlobOffset(off) = self.blob.write_fp16(data);
        let n = self.fresh("w");
        let ty = format!("tensor<fp16, [{}]>", join(shape));
        self.stmts.push(format!(
            "{ty} {n} = const()[name = string(\"{n}\"), val = {ty}(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({off})))];"
        ));
        let v = Val {
            graph: self.id,
            name: n,
            dtype: Dtype::Fp16,
            shape: shape.to_vec(),
        };
        self.size_of(&v);
        v
    }

    // ------------------------------------------------------------------ ops

    /// `cast(x, dtype)` — the only legal way across the fp32/fp16 boundary.
    pub fn cast(&mut self, x: &Val, dtype: Dtype) -> Val {
        self.check_owned("cast", &[x]);
        let d = self.const_str(dtype.mil());
        let out = self.mint("cast", dtype, x.shape.clone());
        self.stmts.push(format!(
            "{} {} = cast(dtype = {d}, x = {})[name = string(\"{}\")];",
            out.ty(),
            out.name,
            x.name,
            out.name
        ));
        self.note(&out, &[x]);
        out
    }

    /// Elementwise binary op with numpy-style broadcasting.
    fn binary(&mut self, op: &str, x: &Val, y: &Val) -> Val {
        self.check_operands(op, &[x, y]);
        let shape = broadcast(op, &x.shape, &y.shape);
        let out = self.mint(op, x.dtype, shape);
        self.stmts.push(format!(
            "{} {} = {op}(x = {}, y = {})[name = string(\"{}\")];",
            out.ty(),
            out.name,
            x.name,
            y.name,
            out.name
        ));
        self.note(&out, &[x, y]);
        out
    }

    /// `add(x, y)`.
    pub fn add(&mut self, x: &Val, y: &Val) -> Val {
        self.binary("add", x, y)
    }

    /// `sub(x, y)`.
    pub fn sub(&mut self, x: &Val, y: &Val) -> Val {
        self.binary("sub", x, y)
    }

    /// `mul(x, y)`.
    pub fn mul(&mut self, x: &Val, y: &Val) -> Val {
        self.binary("mul", x, y)
    }

    /// `real_div(x, y)` — the only division available.
    pub fn real_div(&mut self, x: &Val, y: &Val) -> Val {
        self.binary("real_div", x, y)
    }

    /// Elementwise unary op preserving shape.
    fn unary(&mut self, op: &str, x: &Val) -> Val {
        self.check_operands(op, &[x]);
        let out = self.mint(op, x.dtype, x.shape.clone());
        self.stmts.push(format!(
            "{} {} = {op}(x = {})[name = string(\"{}\")];",
            out.ty(),
            out.name,
            x.name,
            out.name
        ));
        self.note(&out, &[x]);
        out
    }

    /// `relu(x)`.
    pub fn relu(&mut self, x: &Val) -> Val {
        self.unary("relu", x)
    }

    /// `sigmoid(x)`.
    pub fn sigmoid(&mut self, x: &Val) -> Val {
        self.unary("sigmoid", x)
    }

    /// `tanh(x)`.
    pub fn tanh(&mut self, x: &Val) -> Val {
        self.unary("tanh", x)
    }

    /// `silu(x)`, the `x * sigmoid(x)` activation.
    ///
    /// One op rather than a `sigmoid` and a `mul`: those would write and
    /// re-read a whole tensor between them, since the ANE does not fuse.
    pub fn silu(&mut self, x: &Val) -> Val {
        self.unary("silu", x)
    }

    /// `softmax(x, axis)`, where a negative `axis` counts from the end.
    ///
    /// # Panics
    /// Panics if `axis` is outside `x`'s rank.
    pub fn softmax(&mut self, x: &Val, axis: i64) -> Val {
        self.check_operands("softmax", &[x]);
        axis_index("softmax", &x.shape, axis);
        let a = self.const_i32(axis);
        let out = self.mint("sm", x.dtype, x.shape.clone());
        self.stmts.push(format!(
            "{} {} = softmax(axis = {a}, x = {})[name = string(\"{}\")];",
            out.ty(),
            out.name,
            x.name,
            out.name
        ));
        self.note(&out, &[x]);
        out
    }

    /// `layer_norm(x, ...)`: normalize over [`Norm::axes`], then scale and shift.
    ///
    /// # Panics
    /// Panics if an axis is out of range or repeated, if `gamma` or `beta` is
    /// not shaped like the extents of those axes, if either has a dtype other
    /// than `x`'s, or if `epsilon` is not positive.
    pub fn layer_norm(&mut self, x: &Val, norm: Norm<'_>) -> Val {
        self.check_operands("layer_norm", &[x, norm.gamma, norm.beta]);
        norm.check(x);
        let axes = self.const_i32_vec(norm.axes);
        let eps = self.const_scalar(x.dtype, norm.epsilon);
        let out = self.mint("ln", x.dtype, x.shape.clone());
        self.stmts.push(format!(
            "{} {} = layer_norm(axes = {axes}, beta = {}, epsilon = {eps}, gamma = {}, x = {})[name = string(\"{}\")];",
            out.ty(),
            out.name,
            norm.beta.name,
            norm.gamma.name,
            x.name,
            out.name
        ));
        self.note(&out, &[x, norm.gamma, norm.beta]);
        out
    }

    /// Re-emit `x` under the SSA name `name`.
    ///
    /// The framework names an output port after the SSA value the function
    /// returns, and resolves ports by name, so a value a caller must find
    /// under a particular name needs that name in the program text — while
    /// builder results are named automatically.
    ///
    /// This emits an `identity`, which the compiler folds away: against the
    /// same program without one, a dispatch takes the same time from 0.25 MB
    /// to 16 MB, where copying the largest would have cost ~150 us.
    /// [`Graph::traffic`] still counts it, because it prices what the program
    /// says rather than what the compiler makes of it.
    ///
    /// # Panics
    /// Panics if `name` is not a bare MIL identifier, or is already taken.
    pub fn rename(&mut self, name: &str, x: &Val) -> Val {
        self.check_operands("rename", &[x]);
        assert!(is_ident(name), "rename: {name:?} is not a MIL identifier");
        assert!(
            self.taken.insert(name.to_owned()),
            "rename: {name:?} already names a value in this program"
        );
        let out = Val {
            graph: self.id,
            name: name.to_owned(),
            dtype: x.dtype,
            shape: x.shape.clone(),
        };
        self.stmts.push(format!(
            "{} {name} = identity(x = {})[name = string(\"{name}\")];",
            out.ty(),
            x.name
        ));
        self.note(&out, &[x]);
        out
    }

    /// `maximum(x, y)`.
    pub fn max(&mut self, x: &Val, y: &Val) -> Val {
        self.binary("maximum", x, y)
    }

    /// `minimum(x, y)`.
    pub fn min(&mut self, x: &Val, y: &Val) -> Val {
        self.binary("minimum", x, y)
    }

    /// `conv(x, weight, bias)` over `[N, C, H, W]`.
    ///
    /// `weight` is `[C_out, C_in / groups, KH, KW]`. Set `opts.groups` equal to
    /// the channel count for a depthwise bank of independent per-channel FIRs.
    ///
    /// # Panics
    /// Panics if either tensor is not rank 4, if `groups` does not divide both
    /// channel counts, if the weight's input-channel dimension disagrees with
    /// `C_in / groups`, if `bias` is not `[C_out]`, or if the geometry produces
    /// an empty output.
    pub fn conv(&mut self, x: &Val, weight: &Val, bias: Option<&Val>, opts: ConvOpts) -> Val {
        let operands: Vec<&Val> = [x, weight].into_iter().chain(bias).collect();
        self.check_operands("conv", &operands);
        let ([n, _, h, w], [c_out, _, kh, kw]) = check_conv(x, weight, opts);
        if let Some(b) = bias {
            assert_eq!(
                b.shape,
                vec![c_out],
                "conv: bias must be [C_out] = [{c_out}], got {:?}",
                b.shape
            );
        }
        let [pt, pb, pl, pr] = opts.pad;
        let [dil_h, dil_w] = opts.dilations;
        let [stride_h, stride_w] = opts.strides;
        let h_out = conv_extent(h, pt, pb, dil_h, kh, stride_h);
        let w_out = conv_extent(w, pl, pr, dil_w, kw, stride_w);
        assert!(
            h_out > 0 && w_out > 0,
            "conv: degenerate output {h_out}x{w_out}"
        );

        let dil = self.const_i32_vec(&opts.dilations);
        let grp = self.const_i32(opts.groups);
        let padv = self.const_i32_vec(&opts.pad);
        let pad_type = self.const_str(if opts.pad == [0, 0, 0, 0] {
            "valid"
        } else {
            "custom"
        });
        let strides = self.const_i32_vec(&opts.strides);

        let out = self.mint("conv", Dtype::Fp16, vec![n, c_out, h_out, w_out]);
        let bias_arg = bias.map_or(String::new(), |b| format!("bias = {}, ", b.name));
        self.stmts.push(format!(
            "{} {} = conv({bias_arg}dilations = {dil}, groups = {grp}, pad = {padv}, pad_type = {pad_type}, strides = {strides}, weight = {}, x = {})[name = string(\"{}\")];",
            out.ty(),
            out.name,
            weight.name,
            x.name,
            out.name
        ));
        self.note(&out, &operands);
        out
    }

    /// `matmul(x, y)` with optional operand transposes.
    ///
    /// Everything but the trailing two dimensions is a batch, and batches
    /// broadcast: `[1, B, M, K] x [1, N, K]` transposed scores every lane
    /// against one shared table, which is the shape a relative-position term
    /// or a shared projection takes.
    ///
    /// # Panics
    /// Panics if either operand is rank 1, if the batch dimensions do not
    /// broadcast, or if the inner dimensions do not match after the requested
    /// transposes.
    pub fn matmul(&mut self, x: &Val, y: &Val, transpose_x: bool, transpose_y: bool) -> Val {
        self.check_operands("matmul", &[x, y]);
        let (x_batch, [x_rows, x_cols]) = mat_dims("matmul: x", x);
        let (y_batch, [y_rows, y_cols]) = mat_dims("matmul: y", y);

        // Batch dims broadcast, numpy style, which is how one shared table is
        // scored against every lane without a copy per lane. Measured: a
        // [1, B, T, K] x [1, N, K] transposed product, whose operands differ
        // in rank, comes back within 0.04% of the magnitude of the same
        // product computed on the host, which is fp16 rounding on a K-term
        // dot and nothing more.
        let batch = broadcast("matmul: batch dims", x_batch, y_batch);

        let (m, kx) = if transpose_x {
            (x_cols, x_rows)
        } else {
            (x_rows, x_cols)
        };
        let (ky, n) = if transpose_y {
            (y_cols, y_rows)
        } else {
            (y_rows, y_cols)
        };
        assert_eq!(kx, ky, "matmul: inner dims {kx} and {ky} disagree");

        let mut shape = batch;
        shape.push(m);
        shape.push(n);

        let tx = self.const_bool(transpose_x);
        let ty = self.const_bool(transpose_y);
        let out = self.mint("mm", Dtype::Fp16, shape);
        self.stmts.push(format!(
            "{} {} = matmul(transpose_x = {tx}, transpose_y = {ty}, x = {}, y = {})[name = string(\"{}\")];",
            out.ty(),
            out.name,
            x.name,
            y.name,
            out.name
        ));
        self.note(&out, &[x, y]);
        out
    }

    /// `reshape(x, shape)`. The element count must be preserved.
    ///
    /// # Panics
    /// Panics if `shape` has a non-positive dimension — MIL's `-1` inference
    /// is deliberately not supported, since a static shape is knowable here and
    /// tracking it is the whole point — or if it changes the element count.
    pub fn reshape(&mut self, x: &Val, shape: &[i64]) -> Val {
        self.check_operands("reshape", &[x]);
        assert!(
            shape.iter().all(|&d| d > 0),
            "reshape: every dimension must be positive and static, got {shape:?}"
        );
        let want: i64 = shape.iter().product();
        assert_eq!(
            x.numel(),
            want,
            "reshape: {:?} -> {shape:?} changes element count",
            x.shape
        );
        let s = self.const_i32_vec(shape);
        let out = self.mint("rs", x.dtype, shape.to_vec());
        self.stmts.push(format!(
            "{} {} = reshape(shape = {s}, x = {})[name = string(\"{}\")];",
            out.ty(),
            out.name,
            x.name,
            out.name
        ));
        self.note(&out, &[x]);
        out
    }

    /// `transpose(x, perm)`.
    ///
    /// # Panics
    /// Panics unless `perm` is a genuine permutation of `x`'s axes.
    pub fn transpose(&mut self, x: &Val, perm: &[i64]) -> Val {
        self.check_operands("transpose", &[x]);
        assert_eq!(
            perm.len(),
            x.shape.len(),
            "transpose: perm rank must match input"
        );
        // One check covers negative, duplicate and out-of-range axes, and it is
        // what makes the lookup below total.
        let mut sorted = perm.to_vec();
        sorted.sort_unstable();
        assert!(
            sorted
                .iter()
                .enumerate()
                .all(|(i, &p)| i64::try_from(i).is_ok_and(|want| want == p)),
            "transpose: {perm:?} is not a permutation of 0..{}",
            perm.len()
        );
        let shape: Vec<i64> = perm
            .iter()
            .filter_map(|&p| usize::try_from(p).ok())
            .filter_map(|a| x.shape.get(a).copied())
            .collect();
        let p = self.const_i32_vec(perm);
        let out = self.mint("tp", x.dtype, shape);
        self.stmts.push(format!(
            "{} {} = transpose(perm = {p}, x = {})[name = string(\"{}\")];",
            out.ty(),
            out.name,
            x.name,
            out.name
        ));
        self.note(&out, &[x]);
        out
    }

    /// `concat(first, rest, axis)`.
    ///
    /// The leading operand is separate because a concatenation of nothing has
    /// no shape and no dtype: there would be nothing to build a result from.
    ///
    /// # Panics
    /// Panics if the operands disagree in rank, dtype, or in any dimension
    /// other than `axis`, or if `axis` is out of range.
    pub fn concat(&mut self, first: &Val, rest: &[&Val], axis: i64) -> Val {
        let operands: Vec<&Val> = core::iter::once(first)
            .chain(rest.iter().copied())
            .collect();
        self.check_operands("concat", &operands);
        let rank = first.shape.len();
        // A negative axis counts from the end. Anything that does not land in
        // `0..rank` — including one that does not survive the conversion —
        // saturates to a value the assert rejects.
        let from_end = i64::try_from(rank).unwrap_or(i64::MAX);
        let resolved = if axis < 0 {
            axis.saturating_add(from_end)
        } else {
            axis
        };
        let ax = usize::try_from(resolved).unwrap_or(usize::MAX);
        assert!(
            ax < rank,
            "concat: axis {axis} is out of range for rank {rank}"
        );

        // Everything but the concatenated axis has to line up, and the
        // concatenated one accumulates. MIL will catch a mismatch eventually,
        // but by then the error names a generated identifier and not the call
        // that built it.
        let mut cat = first.shape.get(ax).copied().unwrap_or_default();
        // Numbered from 1: operand 0 is `first`, which sets the shape the
        // others are checked against.
        for (i, v) in (1..).zip(rest) {
            assert_eq!(
                v.shape.len(),
                rank,
                "concat: operand {} has rank {} but operand 0 has {rank}",
                i,
                v.shape.len()
            );
            for (d, (&a, &b)) in first.shape.iter().zip(&v.shape).enumerate() {
                if d == ax {
                    cat = cat.saturating_add(b);
                } else {
                    assert_eq!(
                        a, b,
                        "concat on axis {ax}: operand {} shape {:?} disagrees with {:?} at dim {d}",
                        i, v.shape, first.shape
                    );
                }
            }
        }

        let shape: Vec<i64> = first
            .shape
            .iter()
            .enumerate()
            .map(|(d, &n)| if d == ax { cat } else { n })
            .collect();

        let axis_c = self.const_i32(axis);
        let interleave = self.const_bool(false);
        let out = self.mint("cat", first.dtype, shape);
        let list = operands
            .iter()
            .map(|v| v.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        self.stmts.push(format!(
            "{} {} = concat(axis = {axis_c}, interleave = {interleave}, values = ({list}))[name = string(\"{}\")];",
            out.ty(),
            out.name,
            out.name
        ));
        self.note(&out, &operands);
        out
    }

    /// `slice_by_index(x, begin, end)` with unit stride on every axis.
    ///
    /// # Panics
    /// Panics if the bounds are not the input's rank, run outside it, or
    /// describe an empty result.
    pub fn slice(&mut self, x: &Val, begin: &[i64], end: &[i64]) -> Val {
        self.check_operands("slice", &[x]);
        assert_eq!(
            begin.len(),
            x.shape.len(),
            "slice: begin rank must match input"
        );
        assert_eq!(end.len(), x.shape.len(), "slice: end rank must match input");
        for (d, ((&b, &e), &n)) in begin.iter().zip(end).zip(&x.shape).enumerate() {
            assert!(
                0 <= b && b < e && e <= n,
                "slice: dim {d} range {b}..{e} is outside 0..{n}"
            );
        }
        let shape: Vec<i64> = begin
            .iter()
            .zip(end)
            .map(|(b, e)| e.saturating_sub(*b))
            .collect();

        let b = self.const_i32_vec(begin);
        let e = self.const_i32_vec(end);
        let stride = self.const_i32_vec(&vec![1; x.shape.len()]);
        let mask = self.fresh("cm");
        let rank = x.shape.len();
        self.stmts.push(format!(
            "tensor<bool, [{rank}]> {mask} = const()[name = string(\"{mask}\"), val = tensor<bool, [{rank}]>([{}])];",
            vec!["false"; rank].join(", ")
        ));

        let out = self.mint("sl", x.dtype, shape);
        self.stmts.push(format!(
            "{} {} = slice_by_index(begin = {b}, begin_mask = {mask}, end = {e}, end_mask = {mask}, squeeze_mask = {mask}, stride = {stride}, x = {})[name = string(\"{}\")];",
            out.ty(),
            out.name,
            x.name,
            out.name
        ));
        // A slice moves what it takes, not what it points into.
        self.size_of(&out);
        let bytes = self.sizes.get(&out.name).copied().unwrap_or(0);
        self.note_reading(&out, &[x], bytes);
        out
    }

    // --------------------------------------------------------------- output

    /// Serialize the program to MIL text plus its weights blob.
    ///
    /// # Panics
    /// Panics if `outputs` is empty, has a scalar or a value of another graph,
    /// or names the same value twice — the framework would hand back two ports
    /// with one name, and ports are resolved by name.
    #[must_use]
    pub fn finish(&self, outputs: &[&Val]) -> (String, Vec<u8>) {
        assert!(
            !outputs.is_empty(),
            "finish: a program needs at least one output"
        );
        for (i, a) in outputs.iter().enumerate() {
            assert!(
                outputs.iter().take(i).all(|b| b.name != a.name),
                "finish: {:?} is listed as an output twice",
                a.name
            );
            assert!(
                !a.shape.is_empty(),
                "finish: output {:?} is a scalar",
                a.name
            );
        }
        self.check_owned("finish", outputs);
        self.assert_no_dead_ops(outputs);

        // The framework's MIL parser rejects a line break inside buildInfo, so
        // this dict must stay on exactly one line.
        let build_info = format!(
            "dict<string, string>({{{{\"coremlc-component-MIL\", \"3510.2.1\"}}, \
             {{\"coremlc-version\", \"3505.4.1\"}}, \
             {{\"coremltools-component-milinternal\", \"\"}}, \
             {{\"coremltools-version\", \"9.0\"}}, \
             {{\"ane-bridge-nonce\", \"{}\"}}}})",
            escape(&self.nonce)
        );

        let params = self
            .params
            .iter()
            .map(|p| format!("{} {}", p.ty(), p.name))
            .collect::<Vec<_>>()
            .join(", ");

        let mut mil =
            String::with_capacity(self.stmts.len().saturating_mul(128).saturating_add(4096));
        line(&mut mil, format_args!("program(1.3)"));
        line(&mut mil, format_args!("[buildInfo = {build_info}]"));
        line(&mut mil, format_args!("{{"));
        line(&mut mil, format_args!("    func main<ios18>({params}) {{"));
        for s in &self.stmts {
            line(&mut mil, format_args!("        {s}"));
        }
        let outs = outputs
            .iter()
            .map(|v| v.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        line(&mut mil, format_args!("    }} -> ({outs});"));
        line(&mut mil, format_args!("}}"));

        (mil, self.blob.finish())
    }

    /// Write `model.mil` and `weights.bin` into `dir`, creating it if needed.
    ///
    /// Returns the two paths, ready to hand to `ane_bridge::OpenOptions::new`.
    /// # Errors
    /// Returns the underlying [`std::io::Error`] if the directory cannot be
    /// created or either file cannot be written.
    pub fn save<D: AsRef<Path>>(
        &self,
        dir: D,
        outputs: &[&Val],
    ) -> std::io::Result<(std::path::PathBuf, std::path::PathBuf)> {
        let root = dir.as_ref();
        std::fs::create_dir_all(root)?;
        let (mil, weights) = self.finish(outputs);
        let mil_path = root.join("model.mil");
        let w_path = root.join("weights.bin");
        std::fs::write(&mil_path, mil)?;
        std::fs::write(&w_path, weights)?;
        Ok((mil_path, w_path))
    }
}

/// Append `args` and a newline. `String`'s `Write` is infallible, so there is
/// no error to propagate.
fn line(out: &mut String, args: core::fmt::Arguments<'_>) {
    if out.write_fmt(args).is_ok() {
        out.push('\n');
    }
}

/// Numpy-style broadcast of two shapes.
///
/// # Panics
/// Panics if the shapes are incompatible, naming `op` as the operation that
/// asked for them.
fn broadcast(op: &str, a: &[i64], b: &[i64]) -> Vec<i64> {
    // Right-align by padding the shorter shape with leading 1s, which is what
    // numpy broadcasting means.
    fn align(s: &[i64], rank: usize) -> impl Iterator<Item = i64> + '_ {
        core::iter::repeat_n(1, rank.saturating_sub(s.len())).chain(s.iter().copied())
    }
    let rank = a.len().max(b.len());
    align(a, rank)
        .zip(align(b, rank))
        .map(|(da, db)| {
            assert!(
                da == db || da == 1 || db == 1,
                "{op}: shapes {a:?} and {b:?} do not broadcast"
            );
            da.max(db)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::float_cmp,
        reason = "in a test a panic is the failure report, and an exact MIL string \
                  is checked with an exact comparison"
    )]
    use super::*;

    /// A minimal program must carry the header, a one-line buildInfo, the
    /// parameter list and the output tuple.
    #[test]
    fn emits_well_formed_program() {
        let mut g = Graph::new("test-1");
        let x = g.input("x", Dtype::Fp16, &[1, 2, 1, 32]);
        let y = g.relu(&x);
        let (mil, _) = g.finish(&[&y]);

        assert!(mil.starts_with("program(1.3)\n"), "{mil}");
        assert!(
            mil.contains("func main<ios18>(tensor<fp16, [1, 2, 1, 32]> x) {"),
            "{mil}"
        );
        assert!(mil.contains("-> (relu_0);"), "{mil}");

        let build_line = mil.lines().nth(1).unwrap();
        assert!(build_line.starts_with("[buildInfo = "), "{build_line}");
        assert!(
            build_line.ends_with(']'),
            "buildInfo must be a single line: {build_line}"
        );
        assert!(
            build_line.contains("\"ane-bridge-nonce\", \"test-1\""),
            "{build_line}"
        );
    }

    /// A `BLOBFILE` const must point at `@model_path/weights/weight.bin` — the
    /// fixed location `_ANECompiler` materializes the blob to — and carry the
    /// record offset the blob writer handed back.
    #[test]
    fn weight_const_references_blob() {
        let mut g = Graph::new("test-2");
        let x = g.input("x", Dtype::Fp16, &[1, 2, 1, 32]);
        let w = g.weight_fp16(&[2, 1, 1, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let y = g.conv(
            &x,
            &w,
            None,
            ConvOpts {
                pad: [0, 0, 2, 0],
                groups: 2,
                ..ConvOpts::default()
            },
        );
        let (mil, blob) = g.finish(&[&y]);

        assert!(
            mil.contains(
                "BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(64))"
            ),
            "{mil}"
        );
        assert!(mil.contains("tensor<fp16, [2, 1, 1, 3]>"), "{mil}");
        assert_eq!(blob.len(), 64 + 64 + 12, "header + one record + 6 fp16");
    }

    /// Convolution output geometry must follow the padding/stride/dilation rule.
    #[test]
    fn conv_output_shape() {
        let mut g = Graph::new("test-3");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 64]);
        let w = g.weight_fp16(&[4, 1, 1, 8], &[0.0; 32]);

        // Causal depthwise FIR: 8 taps, left-padded, no decimation.
        let same = g.conv(&x, &w, None, ConvOpts::decimating_fir(8, 1, 4));
        assert_eq!(
            same.shape(),
            &[1, 4, 1, 64],
            "causal padding preserves length"
        );

        // Same filter decimating by 4.
        let dec = g.conv(&x, &w, None, ConvOpts::decimating_fir(8, 4, 4));
        assert_eq!(dec.shape(), &[1, 4, 1, 16], "stride 4 decimates by 4");

        // Unpadded: loses taps-1 samples.
        let valid = g.conv(
            &x,
            &w,
            None,
            ConvOpts {
                groups: 4,
                ..ConvOpts::default()
            },
        );
        assert_eq!(valid.shape(), &[1, 4, 1, 57]);
    }

    /// Matmul must agree on the inner dimension and keep the batch dims.
    #[test]
    fn matmul_shapes() {
        let mut graph = Graph::new("test-4");
        let lhs = graph.input("a", Dtype::Fp16, &[1, 1, 16, 32]);
        let rhs = graph.input("b", Dtype::Fp16, &[1, 1, 32, 64]);
        let product = graph.matmul(&lhs, &rhs, false, false);
        assert_eq!(product.shape(), &[1, 1, 16, 64]);

        // transpose_y turns [64, 32] into an effective [32, 64].
        let rhs_t = graph.input("bt", Dtype::Fp16, &[1, 1, 64, 32]);
        let transposed = graph.matmul(&lhs, &rhs_t, false, true);
        assert_eq!(transposed.shape(), &[1, 1, 16, 64]);
    }

    /// `max` is the native op. Composing it from relu loses the smaller operand
    /// to fp16 rounding: `min(1000, 0.001)` came out as 0.
    #[test]
    fn max_is_a_single_op() {
        let mut g = Graph::new("test-5");
        let a = g.input("a", Dtype::Fp16, &[1, 1, 1, 32]);
        let b = g.input("b", Dtype::Fp16, &[1, 1, 1, 32]);
        let m = g.max(&a, &b);
        let (mil, _) = g.finish(&[&m]);

        assert!(mil.contains("maximum(x = a, y = b)"), "{mil}");
        assert_eq!(g.traffic().ops, 1, "one op, not a sub, a relu and an add");
    }

    /// A quote in a caller-supplied string must not be able to close the MIL
    /// literal early, and a newline must not break `buildInfo` across lines —
    /// the framework's parser rejects both.
    #[test]
    fn caller_strings_cannot_break_out_of_literals() {
        let program = |nonce: &str| {
            let mut g = Graph::new(nonce);
            let x = g.input("x", Dtype::Fp16, &[1, 1, 1, 32]);
            let y = g.relu(&x);
            g.finish(&[&y]).0
        };
        let mil = program("nasty \" nonce\nwith a newline");

        let build_line = mil.lines().nth(1).unwrap();
        assert!(
            build_line.ends_with(']'),
            "buildInfo must stay on one line: {build_line}"
        );
        assert!(
            build_line.contains("nasty \\\" nonce\\nwith"),
            "{build_line}"
        );
        assert_eq!(
            mil.lines().count(),
            program("clean").lines().count(),
            "the nonce added a line:\n{mil}"
        );
    }

    /// A weight shaped for the wrong number of groups is the classic way a
    /// depthwise bank turns into something else, so it must not reach MIL.
    #[test]
    #[should_panic(expected = "weight expects")]
    fn conv_rejects_a_weight_that_does_not_match_its_groups() {
        let mut g = Graph::new("test-6");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 64]);
        // Depthwise wants [4, 1, 1, 8]; this asks for a dense filter instead.
        let w = g.weight_fp16(&[4, 4, 1, 8], &vec![0.0; 128]);
        drop(g.conv(
            &x,
            &w,
            None,
            ConvOpts {
                groups: 4,
                ..ConvOpts::default()
            },
        ));
    }

    /// Batch dims of 2 and 3 line up in neither direction, so the product has
    /// no shape and has to fail here rather than come back as something else.
    #[test]
    #[should_panic(expected = "batch dims")]
    fn matmul_rejects_batch_dims_that_do_not_broadcast() {
        let mut g = Graph::new("test-7");
        let a = g.input("a", Dtype::Fp16, &[1, 2, 16, 32]);
        let b = g.input("b", Dtype::Fp16, &[1, 3, 32, 32]);
        drop(g.matmul(&a, &b, false, false));
    }

    /// One shared table scored against every lane: the operands differ in
    /// rank, and the batch broadcasts to the wider one.
    #[test]
    fn matmul_broadcasts_a_shared_operand_across_lanes() {
        let mut g = Graph::new("test-7b");
        let lanes = g.input("lanes", Dtype::Fp16, &[1, 96, 2, 128]);
        let table = g.weight_fp16(&[1, 72, 128], &vec![0.5; 72 * 128]);
        let scores = g.matmul(&lanes, &table, false, true);
        assert_eq!(scores.shape(), [1, 96, 2, 72]);
    }

    /// Concat only joins along one axis; everything else must already agree.
    #[test]
    #[should_panic(expected = "disagrees with")]
    fn concat_rejects_mismatched_dims() {
        let mut g = Graph::new("test-8");
        let a = g.input("a", Dtype::Fp16, &[1, 2, 1, 32]);
        let b = g.input("b", Dtype::Fp16, &[1, 3, 1, 64]);
        drop(g.concat(&a, &[&b], 1));
    }

    /// MIL has no implicit promotion, so a mixed-type elementwise op is a
    /// parse error with no indication of which statement caused it.
    #[test]
    #[should_panic(expected = "insert a cast")]
    fn elementwise_rejects_mixed_dtypes() {
        let mut g = Graph::new("test-9");
        let a = g.input("a", Dtype::Fp32, &[1, 1, 1, 32]);
        let b = g.input("b", Dtype::Fp16, &[1, 1, 1, 32]);
        drop(g.mul(&a, &b));
    }

    /// A cast changes the tracked dtype, and elementwise ops carry it through
    /// rather than assuming everything is fp16.
    #[test]
    fn dtype_follows_the_values() {
        let mut g = Graph::new("test-10");
        let a = g.input("a", Dtype::Fp32, &[1, 1, 1, 32]);
        let h = g.cast(&a, Dtype::Fp16);
        assert_eq!(h.dtype(), Dtype::Fp16);
        assert_eq!(g.mul(&h, &h).dtype(), Dtype::Fp16);
    }

    /// fp32 is a boundary type: arithmetic in it is refused at compile, so the
    /// builder refuses it first, where the offending op is still identifiable.
    #[test]
    #[should_panic(expected = "fp16 only")]
    fn fp32_arithmetic_is_refused() {
        let mut g = Graph::new("test-10b");
        let a = g.input("a", Dtype::Fp32, &[1, 1, 1, 32]);
        drop(g.add(&a, &a));
    }

    /// The bridge pads rows itself, so a width off the 32 grid is ordinary.
    #[test]
    fn unaligned_widths_are_allowed() {
        let mut g = Graph::new("test-w1");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 50]);
        let y = g.slice(&x, &[0, 0, 0, 0], &[1, 4, 1, 1]);
        let (mil, _) = g.finish(&[&y]);
        assert!(mil.contains("tensor<fp16, [1, 4, 1, 50]> x"), "{mil}");
    }

    /// Both graphs name their first tanh `tanh_0`, so without the check this
    /// would compile and read a tensor of the wrong shape.
    #[test]
    #[should_panic(expected = "belongs to another graph")]
    fn a_value_from_another_graph_is_refused() {
        let mut one = Graph::new("one");
        let x = one.input("x", Dtype::Fp16, &[1, 1, 1, 64]);
        let foreign = one.tanh(&x);
        let mut two = Graph::new("two");
        let z = two.input("x", Dtype::Fp16, &[1, 1, 1, 32]);
        drop(two.tanh(&z));
        drop(two.relu(&foreign));
    }

    /// Every op but `cast` fails to compile on fp32, `reshape` included.
    #[test]
    fn only_cast_takes_fp32() {
        type Op = fn(&mut Graph, &Val) -> Val;
        let ops: [(&str, Op); 7] = [
            ("relu", |g, x| g.relu(x)),
            ("softmax", |g, x| g.softmax(x, -1)),
            ("matmul", |g, x| g.matmul(x, x, false, false)),
            ("reshape", |g, x| g.reshape(x, &[1, 1, 1024, 1])),
            ("transpose", |g, x| g.transpose(x, &[0, 1, 3, 2])),
            ("concat", |g, x| g.concat(x, &[x], 1)),
            ("rename", |g, x| g.rename("y", x)),
        ];
        for (name, op) in ops {
            let refused = std::panic::catch_unwind(|| {
                let mut g = Graph::new(name);
                let x = g.input("x", Dtype::Fp32, &[1, 1, 32, 32]);
                op(&mut g, &x)
            });
            assert!(refused.is_err(), "{name} accepted an fp32 operand");
        }
        let mut g = Graph::new("cast");
        let x = g.input("x", Dtype::Fp32, &[1, 1, 32, 32]);
        assert_eq!(g.cast(&x, Dtype::Fp16).dtype(), Dtype::Fp16);
    }

    /// The dilated kernel spans 43 of 32 elements. Dividing the shortfall by
    /// the stride rounds to zero, which used to pass as one output.
    #[test]
    #[should_panic(expected = "degenerate output")]
    fn conv_rejects_a_kernel_larger_than_its_input() {
        let mut g = Graph::new("test-span");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 32]);
        let w = g.weight_fp16(&[4, 1, 1, 15], &[0.0; 60]);
        let opts = ConvOpts {
            strides: [1, 16],
            dilations: [1, 3],
            groups: 4,
            ..ConvOpts::default()
        };
        drop(g.conv(&x, &w, None, opts));
    }

    /// 1e-12 is positive as an f32 and zero as the fp16 the program holds.
    #[test]
    #[should_panic(expected = "must be positive after rounding")]
    fn layer_norm_rejects_an_epsilon_that_rounds_to_zero() {
        let mut g = Graph::new("test-ln-tiny");
        let x = g.input("x", Dtype::Fp16, &[1, 1, 1, 32]);
        let one = g.weight_fp16(&[1], &[1.0]);
        let norm = Norm {
            epsilon: 1e-12,
            ..Norm::channels(&one, &one)
        };
        drop(g.layer_norm(&x, norm));
    }

    #[test]
    #[should_panic(expected = "not finite in fp16")]
    fn scalar_rejects_a_value_beyond_fp16() {
        drop(Graph::new("test-big").scalar_fp16(1e6));
    }

    /// A kernel of 16 or more taps fails to compile, with no line number.
    #[test]
    #[should_panic(expected = "wider than 15")]
    fn conv_rejects_an_oversized_kernel() {
        let mut g = Graph::new("test-k");
        let x = g.input("x", Dtype::Fp16, &[1, 1, 1, 64]);
        let w = g.weight_fp16(&[1, 1, 1, 16], &[0.0; 16]);
        drop(g.conv(&x, &w, None, ConvOpts::conv1d(15, 0)));
    }

    /// Striding a dense convolution is correct and runs at a fraction of the
    /// machine's bandwidth, which no test downstream would notice.
    #[test]
    #[should_panic(expected = "strided dense convolution")]
    fn conv_rejects_a_strided_dense_kernel() {
        let mut g = Graph::new("test-s");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 64]);
        let w = g.weight_fp16(&[4, 4, 1, 1], &[0.0; 16]);
        drop(g.conv(&x, &w, None, ConvOpts::decimating_fir(1, 8, 1)));
    }

    /// The same convolution grouped is the normal way to decimate.
    #[test]
    fn conv_allows_a_strided_grouped_kernel() {
        let mut g = Graph::new("test-s2");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 256]);
        let w = g.weight_fp16(&[4, 1, 1, 1], &[0.0; 4]);
        let y = g.conv(&x, &w, None, ConvOpts::decimating_fir(1, 8, 4));
        assert_eq!(y.shape(), &[1, 4, 1, 32]);
    }

    /// A dead subgraph is compiled rather than pruned, and some of them fail
    /// the whole program, so an unreachable op is always a mistake.
    #[test]
    #[should_panic(expected = "not reachable from any output")]
    fn finish_rejects_an_unreachable_op() {
        let mut g = Graph::new("test-d");
        let x = g.input("x", Dtype::Fp16, &[1, 1, 1, 64]);
        let wanted = g.relu(&x);
        let _orphan = g.tanh(&x);
        drop(g.finish(&[&wanted]));
    }

    /// A slice running past the end of its input is caught before MIL sees it.
    #[test]
    #[should_panic(expected = "outside 0..64")]
    fn slice_rejects_out_of_range_bounds() {
        let mut g = Graph::new("test-11");
        let x = g.input("x", Dtype::Fp16, &[1, 1, 1, 64]);
        drop(g.slice(&x, &[0, 0, 0, 32], &[1, 1, 1, 96]));
    }

    /// Ports are resolved by name, so two outputs with one name is unusable.
    #[test]
    #[should_panic(expected = "twice")]
    fn finish_rejects_a_repeated_output() {
        let mut g = Graph::new("test-12");
        let x = g.input("x", Dtype::Fp16, &[1, 1, 1, 32]);
        let y = g.relu(&x);
        drop(g.finish(&[&y, &y]));
    }

    /// Traffic must count every intermediate written and every operand read,
    /// which is what the ANE actually pays for — elementwise ops do not fuse.
    #[test]
    fn traffic_counts_every_materialized_tensor() {
        let mut graph = Graph::new("test-13");
        let x = graph.input("x", Dtype::Fp16, &[1, 4, 1, 1024]); // 8 KiB
        let squared = graph.mul(&x, &x);
        let out = graph.add(&squared, &x);
        let traffic = graph.traffic();

        assert_eq!(traffic.ops, 2, "two ops, and const attributes are not ops");
        // Each op writes 8192 bytes; mul reads x twice, add reads y and x.
        assert_eq!(traffic.written, 2 * 8192);
        assert_eq!(traffic.read, 4 * 8192);
        assert_eq!(traffic.total(), 6 * 8192);

        // Compulsory traffic is x in, out out: 2 * 8192. So this program moves
        // three times what the computation requires.
        let compulsory = 2 * 8192;
        assert_eq!(traffic.total(), compulsory * 3, "materialization factor");
        drop(out);
    }

    /// A slice moves the bytes it takes, not the bytes of the buffer it names.
    ///
    /// The difference is the whole cost of a resident cache: a graph that
    /// takes one head out of a KV ring sixteen times reads the ring once over,
    /// not sixteen times over, and charging it the latter puts the program an
    /// order of magnitude above what the hardware moves.
    #[test]
    fn a_slice_is_charged_for_what_it_takes() {
        let mut graph = Graph::new("test-slice-traffic");
        // A resident ring: 16 lanes x 64 frames x 64 lanes of fp16 = 128 KiB.
        let ring = graph.input("ring", Dtype::Fp16, &[1, 16, 64, 64]);
        let (heads, width) = (4, 16);
        let mut taken = Vec::new();
        for h in 0..heads {
            taken.push(graph.slice(&ring, &[0, 0, 0, h * width], &[1, 16, 64, (h + 1) * width]));
        }
        let traffic = graph.traffic();

        let ring_bytes = 16 * 64 * 64 * 2;
        assert_eq!(
            traffic.read, ring_bytes,
            "four disjoint slices read the ring exactly once over"
        );
        assert_eq!(traffic.written, ring_bytes, "and write the same out");
        drop(taken);
    }

    /// Weights are re-read on every dispatch, so they are traffic too.
    #[test]
    fn traffic_includes_weights() {
        let mut g = Graph::new("test-14");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 64]); // 512 bytes
        let w = g.weight_fp16(&[4, 1, 1, 8], &[0.0; 32]); // 64 bytes
        drop(g.conv(&x, &w, None, ConvOpts::decimating_fir(8, 1, 4)));
        let t = g.traffic();

        assert_eq!(t.ops, 1);
        assert_eq!(
            t.written, 512,
            "length-preserving conv writes as much as it read"
        );
        assert_eq!(t.read, 512 + 64, "the weight is read too");
    }

    /// Broadcasting must follow numpy rules, including scalar operands.
    #[test]
    fn broadcast_rules() {
        assert_eq!(broadcast("mul", &[1, 512], &[512]), vec![1, 512]);
        assert_eq!(broadcast("mul", &[1, 4, 1, 8], &[]), vec![1, 4, 1, 8]);
        assert_eq!(
            broadcast("mul", &[1, 4, 1, 8], &[1, 4, 1, 1]),
            vec![1, 4, 1, 8]
        );
    }

    /// `layer_norm` must name its gamma and beta and carry a dtype-matched
    /// epsilon, and `Norm::channels` must target the NCHW channel axis.
    #[test]
    fn layer_norm_emits_affine_and_epsilon() {
        let mut g = Graph::new("test-ln");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 32]);
        let gamma = g.weight_fp16(&[4], &[1.0, 1.0, 1.0, 1.0]);
        let beta = g.weight_fp16(&[4], &[0.0, 0.0, 0.0, 0.0]);
        let y = g.layer_norm(&x, Norm::channels(&gamma, &beta));
        let (mil, _) = g.finish(&[&y]);

        assert_eq!(y.shape(), [1, 4, 1, 32], "layer_norm preserves shape");
        assert!(mil.contains("tensor<int32, [1]> cv_2 ="), "{mil}");
        assert!(
            mil.contains("val = tensor<int32, [1]>([1])"),
            "axis 1: {mil}"
        );
        assert!(
            mil.contains("fp16 ck_3 ="),
            "epsilon takes x's dtype: {mil}"
        );
        assert!(
            mil.contains("layer_norm(axes = cv_2, beta = w_1, epsilon = ck_3, gamma = w_0, x = x)"),
            "{mil}"
        );
    }

    /// Gamma shaped unlike the axes being normalized is the silent case --
    /// MIL would broadcast it -- so the builder rejects it.
    #[test]
    #[should_panic(expected = "needs [4]")]
    fn layer_norm_rejects_mismatched_gamma() {
        let mut g = Graph::new("test-ln-bad");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 32]);
        let gamma = g.weight_fp16(&[32], &[1.0; 32]);
        let beta = g.weight_fp16(&[32], &[0.0; 32]);
        drop(g.layer_norm(&x, Norm::channels(&gamma, &beta)));
    }

    /// An axis listed twice would halve the variance it contributes to.
    #[test]
    #[should_panic(expected = "axis 1 is repeated")]
    fn layer_norm_rejects_repeated_axis() {
        let mut g = Graph::new("test-ln-dup");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 32]);
        let gamma = g.weight_fp16(&[4, 4], &[1.0; 16]);
        let beta = g.weight_fp16(&[4, 4], &[0.0; 16]);
        drop(g.layer_norm(
            &x,
            Norm {
                axes: &[1, 1],
                gamma: &gamma,
                beta: &beta,
                epsilon: 1e-5,
            },
        ));
    }

    /// A zero epsilon makes the reciprocal square root of a constant row
    /// infinite, which reaches the output as NaN rather than as an error.
    #[test]
    #[should_panic(expected = "must be positive")]
    fn layer_norm_rejects_zero_epsilon() {
        let mut g = Graph::new("test-ln-eps");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 32]);
        let gamma = g.weight_fp16(&[4], &[1.0; 4]);
        let beta = g.weight_fp16(&[4], &[0.0; 4]);
        drop(g.layer_norm(
            &x,
            Norm {
                axes: &[1],
                gamma: &gamma,
                beta: &beta,
                epsilon: 0.0,
            },
        ));
    }

    /// `softmax` takes a negative axis the way MIL does, and keeps the shape.
    #[test]
    fn softmax_accepts_a_trailing_axis() {
        let mut g = Graph::new("test-sm");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 2, 32]);
        let y = g.softmax(&x, -1);
        let (mil, _) = g.finish(&[&y]);

        assert_eq!(y.shape(), [1, 4, 2, 32]);
        assert!(mil.contains("int32 ci_0 = const()"), "{mil}");
        assert!(mil.contains("val = int32(-1)"), "{mil}");
        assert!(mil.contains("softmax(axis = ci_0, x = x)"), "{mil}");
    }

    /// An axis past the rank would normalize over something the tensor does
    /// not have.
    #[test]
    #[should_panic(expected = "axis 4 is outside a rank-4 tensor")]
    fn softmax_rejects_an_axis_past_the_rank() {
        let mut g = Graph::new("test-sm-bad");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 2, 32]);
        drop(g.softmax(&x, 4));
    }

    /// `silu` is one op, not a `sigmoid` and a `mul` -- the pair would double
    /// the traffic of the largest tensor in a feed-forward block.
    #[test]
    fn silu_is_a_single_op() {
        let mut g = Graph::new("test-silu");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 32]);
        let y = g.silu(&x);
        let (mil, _) = g.finish(&[&y]);

        assert!(mil.contains("silu(x = x)"), "{mil}");
        assert_eq!(g.traffic().ops, 1, "one op");
    }

    /// A value that has to leave the program under a given port name gets it
    /// from `rename`, and the name reaches both the SSA slot and the output
    /// tuple.
    #[test]
    fn rename_binds_an_output_port_name() {
        let mut g = Graph::new("test-rename");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 32]);
        let y = g.silu(&x);
        let out = g.rename("new_kv", &y);
        let (mil, _) = g.finish(&[&out]);

        assert!(
            mil.contains("tensor<fp16, [1, 4, 1, 32]> new_kv = identity(x = silu_0)"),
            "{mil}"
        );
        assert!(mil.contains("-> (new_kv);"), "{mil}");
    }

    /// Two ports with one name is the failure `rename` exists to prevent, so
    /// taking a name twice is an error rather than the later one winning.
    #[test]
    #[should_panic(expected = "already names a value")]
    fn rename_rejects_a_name_already_taken() {
        let mut g = Graph::new("test-rename-dup");
        let x = g.input("x", Dtype::Fp16, &[1, 4, 1, 32]);
        drop(g.rename("x", &x));
    }

    /// A caller-supplied name must not be handed out again by the generator.
    /// The counter alone would do it: `ln_1` is both a name a caller may pick
    /// and the second name a `layer_norm` would mint.
    #[test]
    fn generated_names_avoid_caller_supplied_ones() {
        let mut g = Graph::new("test-collide");
        let x = g.input("relu_1", Dtype::Fp16, &[1, 4, 1, 32]);
        let first = g.relu(&x);
        let second = g.relu(&first);
        let (mil, _) = g.finish(&[&second]);

        assert_eq!(first.name(), "relu_0");
        assert_eq!(second.name(), "relu_2", "relu_1 is the input's name");
        assert!(mil.contains("relu(x = relu_1)"), "{mil}");
        assert!(mil.contains("relu(x = relu_0)"), "{mil}");
    }

    /// Two shapes that line up in neither direction are a build-time error,
    /// not a reshaped result.
    #[test]
    #[should_panic(expected = "do not broadcast")]
    fn broadcast_rejects_incompatible_shapes() {
        drop(broadcast("mul", &[4], &[8]));
    }
}
