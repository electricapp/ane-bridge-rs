//! End-to-end tests covering the full FFI surface.
//!
//! Each test compiles a small MIL program through `_ANECompiler`, which
//! takes ~200-500 ms; tests are therefore slower than typical unit tests.
//! Run with `cargo test --release` for the lowest overhead.

#![allow(
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::as_conversions,
    clippy::panic,
    clippy::print_stdout,
    clippy::dbg_macro,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::missing_assert_message,
    clippy::missing_docs_in_private_items,
    clippy::tests_outside_test_module,
    clippy::std_instead_of_core,
    clippy::std_instead_of_alloc,
    clippy::separated_literal_suffix,
    clippy::unseparated_literal_suffix,
    clippy::unreadable_literal,
    clippy::shadow_unrelated,
    clippy::shadow_reuse,
    clippy::shadow_same,
    clippy::min_ident_chars,
    clippy::float_arithmetic,
    clippy::float_cmp,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::default_numeric_fallback,
    clippy::pattern_type_mismatch,
    clippy::if_then_some_else_none,
    clippy::single_call_fn,
    clippy::needless_pass_by_value,
    clippy::let_underscore_must_use,
    clippy::let_underscore_untyped,
    clippy::redundant_pub_crate,
    clippy::semicolon_outside_block,
    clippy::semicolon_inside_block,
    clippy::semicolon_if_nothing_returned,
    clippy::print_stderr,
    clippy::clone_on_ref_ptr,
    clippy::integer_division_remainder_used,
    clippy::missing_const_for_fn,
    clippy::use_debug,
    clippy::little_endian_bytes,
    clippy::big_endian_bytes,
    clippy::deref_by_slicing,
    clippy::doc_paragraphs_missing_punctuation,
    clippy::doc_markdown,
    clippy::multiple_unsafe_ops_per_block,
    clippy::undocumented_unsafe_blocks,
    clippy::unused_trait_names,
    clippy::string_slice,
    clippy::cast_possible_wrap,
    clippy::cast_ptr_alignment,
    clippy::assertions_on_result_states,
    clippy::borrow_as_ptr,
    clippy::too_many_lines,
    clippy::unused_result_ok,
    clippy::map_with_unused_argument_over_ranges,
    clippy::ignored_unit_patterns,
    clippy::unreachable,
    clippy::decimal_literal_representation,
    clippy::single_char_pattern,
    clippy::cast_precision_loss,
    reason = "integration tests use idiomatic `.unwrap()` / indexing / `as` / \
              `println!` — assertion failure IS the test failure mode"
)]

mod common;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use ane_bridge::{
    BufferAccess, Chain, ChainLink, Dtype, Model, OpenOptions, OpenOptionsEx, QoS, TensorSpec,
    WeightEntry, sys,
};
use ane_bridge_mil::BlobWriter;
use common::Fixture;

const N_ELEM: usize = 64 * 16;
const N_BYTES: usize = N_ELEM * 4;

fn ramp(scale: f32) -> Vec<f32> {
    (0..N_ELEM).map(|i| (i as f32) * scale).collect()
}
fn as_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and every bit pattern is a valid u8.
    unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}
fn as_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: same as `as_bytes`; exclusive borrow promoted to mut.
    unsafe {
        core::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v))
    }
}

fn open_identity() -> Model {
    let fx = Fixture::identity();
    let opts = OpenOptions::new(fx.mil_path(), fx.weights_path());
    // The library copies MIL+weights into its own NSTemporaryDirectory
    // at open time, so the fixture's TempDir can be dropped after open.
    Model::open(&opts).expect("open identity")
}

// ---- Schema / lifecycle ----

#[test]
fn schema_matches_declared() {
    let m = open_identity();
    assert_eq!(m.num_inputs(), 1);
    assert_eq!(m.num_outputs(), 1);
    assert_eq!(m.input_nbytes(0), N_BYTES);
    assert_eq!(m.output_nbytes(0), N_BYTES);
    assert_eq!(m.input_nbytes(99), 0, "out-of-range idx should return 0");
}

#[test]
fn open_with_invalid_mil_path_returns_io_error() {
    let opts = OpenOptions::new("/nonexistent/model.mil", "/nonexistent/weights.bin");
    let err = Model::open(&opts).expect_err("should fail");
    assert_eq!(err.status, sys::AneStatus::Io);
    assert!(!err.message.is_empty(), "error message should not be empty");
}

#[test]
fn open_with_invalid_mil_returns_compile_error() {
    let dir = tempfile::tempdir().unwrap();
    let mil = dir.path().join("model.mil");
    std::fs::write(&mil, "this is not MIL text").unwrap();
    let wts = dir.path().join("weights.bin");
    std::fs::write(&wts, b"\x00").unwrap();
    let opts = OpenOptions::new(mil.to_str().unwrap(), wts.to_str().unwrap());
    let err = Model::open(&opts).expect_err("should fail compile");
    assert!(
        matches!(err.status, sys::AneStatus::Compile | sys::AneStatus::Load),
        "expected Compile/Load, got {:?}",
        err.status
    );
}

#[test]
fn tensor_spec_nbytes_is_product() {
    let s = TensorSpec::new("x", Dtype::Fp16, &[2, 3, 4, 5]);
    assert_eq!(s.nbytes(), 2 * 3 * 4 * 5 * 2);
}

/// A shape large enough to overflow `usize` multiplication must
/// return 0 (sentinel for "invalid"), not a wrapped small value. A
/// wrapped value would cause downstream `Buffer` allocation to be
/// smaller than the actual tensor → ANE writes past the buffer end.
#[test]
fn tensor_spec_nbytes_overflow_returns_zero() {
    let s = TensorSpec::new("x", Dtype::Fp32, &[i64::MAX, 2, 2, 2]);
    assert_eq!(
        s.nbytes(),
        0,
        "expected 0 on overflow, got wrapped {}",
        s.nbytes(),
    );
}

/// Negative shape entries must also yield 0 (invalid), not be cast
/// to a huge positive `size_t`.
#[test]
fn tensor_spec_nbytes_negative_dim_returns_zero() {
    let s = TensorSpec::new("x", Dtype::Fp32, &[2, -1, 4]);
    assert_eq!(s.nbytes(), 0);
}

/// Rank-0 (scalar) specs should report a single-element byte count.
#[test]
fn tensor_spec_nbytes_rank_zero_is_element_size() {
    assert_eq!(TensorSpec::new("x", Dtype::Fp32, &[]).nbytes(), 4);
    assert_eq!(TensorSpec::new("x", Dtype::Fp16, &[]).nbytes(), 2);
    assert_eq!(TensorSpec::new("x", Dtype::UInt8, &[]).nbytes(), 1);
}

/// A spec whose product overflows `usize` on the C side (via the
/// C schema parser) must be rejected at `Model::open`, not silently
/// accepted with a wrapped byte count.
///
/// `Model::input` / `Model::output` return the framework-derived
/// schema. For the identity MIL of shape [1, 64, 1, 16] we expect to
/// see fp32 NCHW with N=1, C=64, H=1, W=16 reflected back.
#[test]
fn model_input_output_reflect_framework_schema() {
    let m = open_identity();
    let inp = m.input(0).expect("input 0");
    let out = m.output(0).expect("output 0");

    assert_eq!(inp.dtype(), Dtype::Fp32);
    assert_eq!(inp.shape(), &[1, 64, 1, 16]);
    assert_eq!(inp.name(), "x");
    assert_eq!(inp.nbytes(), N_BYTES);

    assert_eq!(out.dtype(), Dtype::Fp32);
    assert_eq!(out.shape(), &[1, 64, 1, 16]);
    // The framework reports outputs as "<name>@output" — the C
    // parser strips the suffix so users see the MIL-declared name.
    assert_eq!(out.name(), "y");
    assert_eq!(out.nbytes(), N_BYTES);
}

#[test]
#[allow(clippy::multiple_unsafe_ops_per_block)]
fn dtype_size_matches() {
    // SAFETY:
    // `ane_dtype_size` is a pure function over a `#[repr(C)]` enum
    // value; it dereferences no pointers, takes no resources, and has
    // no preconditions. Calling it repeatedly is therefore sound.
    let sizes = unsafe {
        [
            sys::ane_dtype_size(sys::AneDtype::Fp32),
            sys::ane_dtype_size(sys::AneDtype::Fp16),
            sys::ane_dtype_size(sys::AneDtype::Int32),
            sys::ane_dtype_size(sys::AneDtype::Int64),
            sys::ane_dtype_size(sys::AneDtype::UInt8),
            sys::ane_dtype_size(sys::AneDtype::Int8),
        ]
    };
    assert_eq!(sizes, [4, 2, 4, 8, 1, 1]);
}

// ---- Byte-ptr fast path ----

#[test]
fn round_trip_byte_path() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    let input = ramp(0.01);
    let mut output = vec![0_f32; N_ELEM];
    req.set_input_bytes(0, as_bytes(&input)).unwrap();
    req.run(QoS::Default).unwrap();
    req.get_output_bytes(0, as_bytes_mut(&mut output)).unwrap();
    for i in 0..16 {
        assert!(
            (output[i] - input[i]).abs() < 1e-2,
            "i={} in={} out={}",
            i,
            input[i],
            output[i]
        );
    }
}

#[test]
fn set_input_with_wrong_size_returns_invalid_arg() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    let bad = vec![0_u8; N_BYTES - 1];
    let err = req
        .set_input_bytes(0, &bad)
        .expect_err("size mismatch should fail");
    assert_eq!(err.status, sys::AneStatus::InvalidArg);
}

#[test]
fn get_output_before_submit_returns_error() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    let mut out = vec![0_u8; N_BYTES];
    let err = req
        .get_output_bytes(0, &mut out)
        .expect_err("output not ready");
    // Either NotDone (no result captured yet) or InvalidArg (no buffer
    // bound) is acceptable — both reflect "you can't read an output
    // before submit + bind". The C side picks one priority order.
    assert!(
        matches!(
            err.status,
            sys::AneStatus::NotDone | sys::AneStatus::InvalidArg
        ),
        "expected NotDone/InvalidArg, got {:?}",
        err.status,
    );
}

// ---- Zero-copy bind path ----

#[test]
fn round_trip_zero_copy() {
    let m = open_identity();
    let mut in_buf = m.input_buffer(0).unwrap();
    let out_buf = m.output_buffer(0).unwrap();
    in_buf
        .with_locked(BufferAccess::Write, |bytes| {
            for (i, chunk) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let v = (i as f32) * 0.02;
                *chunk = v.to_le_bytes();
            }
        })
        .unwrap();
    let mut req = m.request().unwrap();
    req.bind_input(0, in_buf).unwrap();
    req.bind_output(0, out_buf).unwrap();

    req.run(QoS::Default).unwrap();

    let out_ref = req.output_buffer_mut(0).expect("output bound");
    let first = out_ref
        .with_read(|bytes| f32::from_le_bytes(bytes[0..4].try_into().unwrap()))
        .unwrap();
    assert!(first.abs() < 1e-2);
    let eighth = out_ref
        .with_read(|bytes| f32::from_le_bytes(bytes[28..32].try_into().unwrap()))
        .unwrap();
    assert!((eighth - 0.14).abs() < 1e-2, "got {eighth}");
}

#[test]
fn buffer_iosurface_id_is_nonzero() {
    let m = open_identity();
    let b = m.input_buffer(0).unwrap();
    assert!(b.iosurface_id() != 0);
    assert_eq!(b.nbytes(), N_BYTES);
}

// ---- Async submit / wait ----

#[test]
fn submit_then_wait_completes() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    req.submit(QoS::Default).unwrap();
    req.wait(-1).unwrap();
    assert!(req.is_done());
}

#[test]
fn second_submit_while_in_flight_returns_busy() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    req.submit(QoS::Default).unwrap();
    // Race: the eval is ~100 µs so the BUSY path is hit if we submit fast.
    let err = req.submit(QoS::Default);
    // Either it raced and we get Busy, or it completed already. Both fine.
    if let Err(e) = err {
        assert_eq!(e.status, sys::AneStatus::Busy);
    }
    req.wait(-1).unwrap();
}

#[test]
fn wait_with_zero_timeout_polls() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    req.run(QoS::Default).unwrap();
    // After run completes, polling should return Ok immediately.
    req.wait(0).unwrap();
}

#[test]
fn resubmit_without_intervening_wait_stays_balanced() {
    // Regression: submitting again after a completion but *before* calling
    // wait() used to leave a stale semaphore count. The next timed wait()
    // then consumed that stale signal and returned *before* the new eval
    // finished — so `is_done()` could still be false right after `wait`
    // returned Ok. The request is now one locked state, with no count to get
    // out of step. Repeated to shake out the timing window.
    let m = open_identity();
    let mut req = m.request().unwrap();
    let input = ramp(0.01);
    let mut out = vec![0_f32; N_ELEM];
    for k in 0..128 {
        req.set_input_bytes(0, as_bytes(&input)).unwrap();
        req.submit(QoS::Default).unwrap();
        // Spin until the worker has completed AND signaled the semaphore,
        // so the next submit exercises the stale-signal window.
        while !req.is_done() {
            std::hint::spin_loop();
        }
        // Re-arm and submit again with no intervening wait().
        req.set_input_bytes(0, as_bytes(&input)).unwrap();
        req.submit(QoS::Default).unwrap();
        req.wait(-1).unwrap();
        assert!(
            req.is_done(),
            "wait() returned before the resubmitted eval completed (iter {k})"
        );
        req.get_output_bytes(0, as_bytes_mut(&mut out)).unwrap();
        assert!(
            (out[0] - input[0]).abs() < 1e-2 && (out[15] - input[15]).abs() < 1e-2,
            "stale/premature output at iter {k}: {:?}",
            &out[..4]
        );
    }
}

// ---- Results are only ever those of a successful eval ----

#[test]
fn outputs_are_unreadable_until_an_eval_succeeds() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    let mut out = vec![0_u8; N_BYTES];
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    req.bind_output(0, m.output_buffer(0).unwrap()).unwrap();
    let err = req.get_output_bytes(0, &mut out).unwrap_err();
    assert_eq!(err.status, sys::AneStatus::NotDone, "never ran");

    req.run(QoS::Default).unwrap();
    req.get_output_bytes(0, &mut out).unwrap();

    // An unloaded model fails every eval.
    m.unload().unwrap();
    let failed = req.run(QoS::Default).unwrap_err();
    assert_eq!(failed.status, sys::AneStatus::Eval);
    let err = req.get_output_bytes(0, &mut out).unwrap_err();
    assert_eq!(err.status, sys::AneStatus::Eval, "stale bytes handed out");
    assert_eq!(err.message, failed.message);
}

#[test]
fn a_model_unloads_once() {
    let m = open_identity();
    m.unload().unwrap();
    let err = m.unload().unwrap_err();
    assert_eq!(err.status, sys::AneStatus::InvalidArg);
}

#[test]
fn procedure_index_is_range_checked() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    for idx in [-1, 1, 7, i32::MAX] {
        let err = req.set_procedure_index(idx).unwrap_err();
        assert_eq!(err.status, sys::AneStatus::InvalidArg, "index {idx}");
    }
    assert_eq!(req.procedure_index(), 0);
}

// ---- Chains need an entitlement; without it they must fail cleanly ----

#[test]
fn chain_without_entitlement_is_unsupported() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    req.bind_output(0, m.output_buffer(0).unwrap()).unwrap();
    let mut chain = Chain::new(vec![(req, ChainLink::default())]).unwrap();
    // This used to throw an Objective-C exception, which aborts the process.
    let err = chain.enqueue(QoS::Default).unwrap_err();
    assert_eq!(err.status, sys::AneStatus::Unsupported);
}

#[test]
fn chain_with_an_unbound_request_is_refused() {
    let m = open_identity();
    let req = m.request().unwrap();
    let err = Chain::new(vec![(req, ChainLink::default())]).unwrap_err();
    assert_eq!(err.status, sys::AneStatus::InvalidArg);
}

// ---- Extended open ----

#[test]
fn open_ex_explains_its_errors() {
    let garbage = OpenOptionsEx::from_bytes(b"this is not MIL".to_vec());
    let missing = OpenOptionsEx::from_path("/nonexistent/model.mil");
    for (opts, status) in [
        (garbage, sys::AneStatus::Compile),
        (missing, sys::AneStatus::Io),
    ] {
        let err = Model::open_ex(&opts).unwrap_err();
        assert_eq!(err.status, status);
        assert!(!err.message.is_empty(), "{status:?} has no message");
    }
}

/// Blobs are found by the path the MIL names, so two files that share a name
/// in different folders are different weights.
#[test]
fn weights_may_live_in_subfolders() {
    let blob = |value: f32| {
        let mut w = BlobWriter::new();
        w.write_fp16(&[value]);
        w.finish()
    };
    let konst = |name: &str, path: &str| {
        format!(
            r#"tensor<fp16, [1, 1, 1, 1]> {name} = const()[name = string("{name}"), val = tensor<fp16, [1, 1, 1, 1]>(BLOBFILE(path = string("{path}"), offset = uint64(64)))];"#
        )
    };
    let (enc, dec) = ("@model_path/enc/weight.bin", "@model_path/dec/weight.bin");
    let mil = format!(
        r#"program(1.3)
[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}, {{"ane-bridge-test", "{}"}}}})]
{{
    func main<ios18>(tensor<fp16, [1, 1, 1, 32]> x) {{
        {}
        {}
        tensor<fp16, [1, 1, 1, 32]> h = mul(x = x, y = a)[name = string("h")];
        tensor<fp16, [1, 1, 1, 32]> y = sub(x = h, y = b)[name = string("y")];
    }} -> (y);
}}
"#,
        common::unique_token(),
        konst("a", enc),
        konst("b", dec),
    );
    let opts = OpenOptionsEx::from_bytes(mil.into_bytes())
        .weight(WeightEntry::from_bytes(enc, blob(4.0)))
        .weight(WeightEntry::from_bytes(dec, blob(1.0)));
    let m = Model::open_ex(&opts).unwrap();
    let mut req = m.request().unwrap();
    let ones: Vec<u8> = [0x3c00_u16; 32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    req.set_input_bytes(0, &ones).unwrap();
    req.run(QoS::Default).unwrap();
    let mut out = [0_u8; 64];
    req.get_output_bytes(0, &mut out).unwrap();
    assert_eq!(
        u16::from_le_bytes([out[0], out[1]]),
        0x4200,
        "1 * 4 - 1 = 3"
    );
}

#[test]
fn weight_names_must_stay_under_the_model_path() {
    let open = |names: &[&str]| {
        let weights = names
            .iter()
            .map(|&n| WeightEntry::from_bytes(n, vec![0; 64]))
            .collect();
        Model::open_ex(&OpenOptionsEx::from_bytes(b"x".to_vec()).weights(weights)).unwrap_err()
    };
    let twice = "@model_path/weights/a.bin";
    for names in [
        &["weight.bin"][..],
        &["@model_path/"],
        &["@model_path/../../escape.bin"],
        &["@model_path/weights//a.bin"],
        &[twice, twice],
    ] {
        assert_eq!(open(names).status, sys::AneStatus::InvalidArg, "{names:?}");
    }
}

// ---- Completion callback ----

/// `submit_async` used to install its own callback over the user's.
#[test]
fn submit_async_keeps_the_user_callback() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    let count = Arc::new(AtomicU32::new(0));
    let seen = count.clone();
    req.on_complete(move |_| {
        seen.fetch_add(1, Ordering::SeqCst);
    })
    .unwrap();
    block_on(req.submit_async(QoS::Default).unwrap()).unwrap();
    assert_eq!(
        count.load(Ordering::SeqCst),
        1,
        "fires before the await ends"
    );
    req.run(QoS::Default).unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

/// An executor thread must not sit through somebody's slow callback.
#[test]
fn submit_async_does_not_wait_for_a_running_callback() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    let (release, gate) = std::sync::mpsc::channel::<()>();
    req.on_complete(move |_| assert!(gate.recv().is_err()))
        .unwrap();
    req.submit(QoS::Default).unwrap();
    req.wait(-1).unwrap();
    // The callback is now blocked until `release` is dropped: if this submit
    // waited for it, the test would hang.
    drop(req.submit_async(QoS::Default).unwrap());
    drop(release);
    req.wait(-1).unwrap();
}

/// `run` fires the callback on the calling thread, and could do so while the
/// previous submission's callback was still on its worker thread: two `&mut`
/// to one closure.
#[test]
fn callbacks_of_one_request_never_overlap() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    let running = Arc::new(AtomicU32::new(0));
    let overlaps = Arc::new(AtomicU32::new(0));
    let (running_cb, overlaps_cb) = (running, overlaps.clone());
    req.on_complete(move |_| {
        if running_cb.fetch_add(1, Ordering::SeqCst) != 0 {
            overlaps_cb.fetch_add(1, Ordering::SeqCst);
        }
        thread::sleep(std::time::Duration::from_millis(20));
        running_cb.fetch_sub(1, Ordering::SeqCst);
    })
    .unwrap();
    for _ in 0..5 {
        req.submit(QoS::Default).unwrap();
        req.wait(-1).unwrap();
        req.run(QoS::Default).unwrap();
    }
    assert_eq!(overlaps.load(Ordering::SeqCst), 0);
}

#[test]
fn completion_callback_fires_on_success() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    let counter = Arc::new(Mutex::new(0_u32));
    let counter_cb = counter.clone();
    req.on_complete(move |result| {
        assert!(result.is_ok());
        *counter_cb.lock().unwrap() += 1;
    })
    .unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    for _ in 0..5 {
        req.run(QoS::Default).unwrap();
    }
    assert_eq!(*counter.lock().unwrap(), 5);
}

#[test]
fn completion_callback_can_be_replaced_when_idle() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.on_complete(|_| {}).unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    req.run(QoS::Default).unwrap();
    // Replace (request is idle after run).
    let hit = Arc::new(Mutex::new(false));
    let hit_cb = hit.clone();
    req.on_complete(move |_| *hit_cb.lock().unwrap() = true)
        .unwrap();
    req.run(QoS::Default).unwrap();
    assert!(*hit.lock().unwrap());
}

#[test]
fn last_error_is_empty_on_success() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    req.run(QoS::Default).unwrap();
    assert_eq!(req.last_error(), "");
}

// ---- Async / Future ----

/// Minimal `block_on` so we don't need a runtime dependency in tests.
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    struct ThreadWaker(std::thread::Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker: Waker = Arc::new(ThreadWaker(std::thread::current())).into();
    let mut ctx = Context::from_waker(&waker);
    let mut f = std::pin::pin!(f);
    loop {
        match f.as_mut().poll(&mut ctx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

#[test]
fn submit_async_resolves_to_ok() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    block_on(async { req.submit_async(QoS::Default).expect("submit_async").await })
        .expect("future resolved Err");
    assert!(req.is_done());
}

#[test]
fn submit_async_many_in_a_row() {
    let m = open_identity();
    let mut req = m.request().unwrap();
    req.set_input_bytes(0, as_bytes(&ramp(0.01))).unwrap();
    block_on(async {
        for _ in 0..10 {
            req.submit_async(QoS::Default)
                .expect("submit_async")
                .await
                .expect("await");
        }
    });
    let mut out = vec![0_f32; N_ELEM];
    req.get_output_bytes(0, as_bytes_mut(&mut out)).unwrap();
    let input = ramp(0.01);
    for i in 0..8 {
        assert!((out[i] - input[i]).abs() < 1e-2);
    }
}

// ---- Multi-IO ----

#[test]
fn two_inputs_two_outputs() {
    let fx = Fixture::dual_io();
    let opts = OpenOptions::new(fx.mil_path(), fx.weights_path());
    let m = Model::open(&opts).unwrap();
    assert_eq!(m.num_inputs(), 2);
    assert_eq!(m.num_outputs(), 2);

    let mut req = m.request().unwrap();
    let a = ramp(0.01);
    let b = ramp(-0.02);
    let mut ya = vec![0_f32; N_ELEM];
    let mut yb = vec![0_f32; N_ELEM];
    req.set_input_bytes(0, as_bytes(&a)).unwrap();
    req.set_input_bytes(1, as_bytes(&b)).unwrap();
    req.run(QoS::Default).unwrap();
    req.get_output_bytes(0, as_bytes_mut(&mut ya)).unwrap();
    req.get_output_bytes(1, as_bytes_mut(&mut yb)).unwrap();
    for i in 0..8 {
        assert!((ya[i] - a[i]).abs() < 1e-2);
        assert!((yb[i] - b[i]).abs() < 1e-2);
    }
}

// ---- Concurrent requests against the same model ----

#[test]
fn concurrent_requests() {
    let m = Arc::new(open_identity());
    let n_threads = 4;
    let n_iters = 10;
    let handles: Vec<_> = (0..n_threads)
        .map(|t| {
            let m = m.clone();
            thread::spawn(move || {
                let mut req = m.request().unwrap();
                let input = ramp(0.01 * (t + 1) as f32);
                req.set_input_bytes(0, as_bytes(&input)).unwrap();
                let mut out = vec![0_f32; N_ELEM];
                for _ in 0..n_iters {
                    req.run(QoS::Default).unwrap();
                }
                req.get_output_bytes(0, as_bytes_mut(&mut out)).unwrap();
                // Each thread had its own input — verify they don't bleed.
                for i in 0..8 {
                    assert!(
                        (out[i] - input[i]).abs() < 1e-2,
                        "thread {} idx {}: in={} out={}",
                        t,
                        i,
                        input[i],
                        out[i]
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("thread panic");
    }
}
