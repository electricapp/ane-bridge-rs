//! How tensors are laid out in their surfaces.
//!
//! The ANE pads every row to 64 bytes. A bridge that ignores that works for the
//! widths people usually try, and for the rest either fails at dispatch or
//! returns shifted data with no error — so every test here uses awkward shapes
//! and compares every element.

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
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "integration tests use idiomatic `.unwrap()` / indexing / `as` / \
              `println!` — assertion failure IS the test failure mode"
)]

mod common;

use ane_bridge::{BufferAccess, Model, OpenOptions, QoS, TensorLayout, sys::AneStatus};
use ane_bridge_mil::{Dtype, Graph, Val};
use common::{Fixture, unique_token};

/// Shapes whose fp16 rows are and are not a multiple of 64 bytes.
const SHAPES: &[&[i64]] = &[
    &[1, 4, 1, 64],
    &[1, 4, 1, 50],
    &[1, 4, 1, 16],
    &[1, 4, 3, 50],
    &[1, 1, 64, 1],
    &[1, 512, 1, 1],
    &[1, 100, 1, 4082], // used to run, and return shifted channels
    &[1, 3, 100, 100],
    &[1, 2, 3, 4, 50],
];

fn open(graph: &Graph, outputs: &[&Val]) -> Model {
    let fx = Fixture::from_graph(graph, outputs);
    Model::open(&OpenOptions::new(fx.mil_path(), fx.weights_path())).expect("open")
}

/// `y = relu(x)`, the identity on the positive values `ramp` makes.
fn relu(shape: &[i64]) -> Model {
    let mut g = Graph::new(unique_token());
    let x = g.input("x", Dtype::Fp16, shape);
    let y = g.relu(&x);
    open(&g, &[&y])
}

/// Dense fp16 bytes for `n` elements, distinct within any run of 1000.
fn ramp(n: usize) -> Vec<u8> {
    (0..n)
        .flat_map(|i| (0x3c00 + (i % 1000) as u16).to_le_bytes())
        .collect()
}

/// Where each dense row of a tensor of this shape starts in its surface.
fn row_offsets(shape: &[i64], layout: &TensorLayout) -> Vec<usize> {
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    let (n, d, c, h) = match dims[..] {
        [n, c, h, _] => (n, 1, c, h),
        [n, d, c, h, _] => (n, d, c, h),
        _ => panic!("rank {}", dims.len()),
    };
    let mut rows = Vec::new();
    for n in 0..n {
        for d in 0..d {
            for c in 0..c {
                for h in 0..h {
                    rows.push(
                        n * layout.batch_stride
                            + d * layout.depth_stride
                            + c * layout.plane_stride
                            + h * layout.row_stride,
                    );
                }
            }
        }
    }
    rows
}

#[test]
fn byte_path_round_trips_every_shape() {
    for &shape in SHAPES {
        let model = relu(shape);
        let input = ramp(shape.iter().product::<i64>() as usize);
        assert_eq!(model.input_nbytes(0), input.len(), "{shape:?}: dense size");

        let mut req = model.request().expect("request");
        req.set_input_bytes(0, &input).expect("set input");
        req.run(QoS::Default)
            .unwrap_or_else(|e| panic!("{shape:?}: {e}"));
        let mut output = vec![0_u8; input.len()];
        req.get_output_bytes(0, &mut output).expect("get output");
        assert!(output == input, "{shape:?}: output differs from input");
    }
}

#[test]
fn zero_copy_round_trips_using_the_reported_layout() {
    for &shape in SHAPES {
        let model = relu(shape);
        let dense = ramp(shape.iter().product::<i64>() as usize);
        let row_nbytes = 2 * *shape.last().unwrap() as usize;
        let in_rows = row_offsets(shape, &model.input_layout(0).unwrap());
        let out_rows = row_offsets(shape, &model.output_layout(0).unwrap());

        let mut input = model.input_buffer(0).unwrap();
        input
            .with_locked(BufferAccess::Write, |surface| {
                for (row, &at) in dense.chunks(row_nbytes).zip(&in_rows) {
                    surface[at..at + row_nbytes].copy_from_slice(row);
                }
            })
            .unwrap();
        let mut req = model.request().unwrap();
        req.bind_input(0, input).unwrap();
        req.bind_output(0, model.output_buffer(0).unwrap()).unwrap();
        req.run(QoS::Default).unwrap();
        let same = req
            .output_buffer_mut(0)
            .unwrap()
            .with_read(|surface| {
                dense
                    .chunks(row_nbytes)
                    .zip(&out_rows)
                    .all(|(row, &at)| surface[at..at + row_nbytes] == *row)
            })
            .unwrap();
        assert!(same, "{shape:?}: output differs from input");
    }
}

/// The ANE would read and write past the end of a buffer that has room for the
/// dense tensor but not for its padding.
#[test]
fn binding_a_buffer_without_room_for_padding_is_refused() {
    let model = relu(&[1, 4, 1, 50]);
    assert_eq!(model.input_nbytes(0), 400);
    assert_eq!(model.input_layout(0).unwrap().surface_nbytes, 512);
    assert_eq!(model.input_buffer(0).unwrap().nbytes(), 512);

    let mut req = model.request().unwrap();
    let small = || model.buffer(400).unwrap();
    let refused = req.bind_input(0, small()).unwrap_err();
    assert_eq!(refused.status, AneStatus::InvalidArg);
    let refused = req.bind_output(0, small()).unwrap_err();
    assert_eq!(refused.status, AneStatus::InvalidArg);
}

/// The shape must list axes in the order the bytes are in. Slicing axis 1 of a
/// rank-5 tensor shows which bytes the ANE takes that axis to be.
#[test]
fn rank_5_shape_matches_the_byte_order() {
    let mut g = Graph::new(unique_token());
    let x = g.input("x", Dtype::Fp16, &[1, 2, 3, 4, 64]);
    let y = g.slice(&x, &[0, 1, 0, 0, 0], &[1, 2, 3, 4, 64]);
    let model = open(&g, &[&y]);
    assert_eq!(model.input(0).unwrap().shape(), [1, 2, 3, 4, 64]);

    let input = ramp(2 * 3 * 4 * 64);
    let mut req = model.request().unwrap();
    req.set_input_bytes(0, &input).unwrap();
    req.run(QoS::Default).unwrap();
    let mut output = vec![0_u8; input.len() / 2];
    req.get_output_bytes(0, &mut output).unwrap();
    assert!(
        output == input[input.len() / 2..],
        "axis 1 is not outermost"
    );
}

/// A pixel buffer keeps the channels of a pixel together: the dense bytes are
/// BGRA pixels, while the tensor made from them is planar.
#[test]
fn pixel_buffer_bytes_are_pixels() {
    let (h, w) = (64, 50);
    let fx = Fixture::from(&format!(
        r#"program(1.3)
[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}, {{"ane-bridge-test", "{}"}}}})]
{{
    func main<ios18>(pixel_buffer<FMT_32BGRA, shape=[{h}, {w}]> image) {{
        tensor<uint8, [4, {h}, {w}]> raw = pixel_buffer_to_tensor(input = image);
        string half = const()[name = string("half"), val = string("fp16")];
        tensor<fp16, [4, {h}, {w}]> planar = cast(dtype = half, x = raw)[name = string("planar")];
        tensor<int32, [4]> dims = const()[name = string("dims"), val = tensor<int32, [4]>([1, 4, {h}, {w}])];
        tensor<fp16, [1, 4, {h}, {w}]> y = reshape(shape = dims, x = planar)[name = string("y")];
    }} -> (y);
}}
"#,
        unique_token()
    ));
    let model = Model::open(&OpenOptions::new(fx.mil_path(), fx.weights_path())).expect("open");
    assert_eq!(model.input_layout(0).unwrap().interleave, 4);

    // Each byte is 0 or 1, so its fp16 value is one of two bit patterns.
    let pixels: Vec<u8> = (0..h * w * 4).map(|i| u8::from(i % 7 < 3)).collect();
    let mut req = model.request().unwrap();
    req.set_input_bytes(0, &pixels).unwrap();
    req.run(QoS::Default).unwrap();
    let mut planar = vec![0_u8; h * w * 4 * 2];
    req.get_output_bytes(0, &mut planar).unwrap();
    for (i, bits) in planar.as_chunks::<2>().0.iter().enumerate() {
        let (channel, pixel) = (i / (h * w), i % (h * w));
        let want = if pixels[pixel * 4 + channel] == 1 {
            0x3c00
        } else {
            0
        };
        assert_eq!(
            u16::from_le_bytes(*bits),
            want,
            "channel {channel} pixel {pixel}"
        );
    }
}

/// `min` and `max` are exact. Composed from relu, `min(1000, 0.001)` was 0 and
/// `max(60000, -60000)` was 5536.
#[test]
fn min_and_max_are_exact() {
    let mut g = Graph::new(unique_token());
    let x = g.input("x", Dtype::Fp16, &[1, 1, 1, 32]);
    let (small, low) = (g.scalar_fp16(0.001), g.scalar_fp16(-60000.0));
    let min = g.min(&x, &small);
    let min = g.rename("smaller", &min);
    let max = g.max(&x, &low);
    let max = g.rename("larger", &max);
    let model = open(&g, &[&min, &max]);

    let thousand = 0x63d0_u16; // 1000.0
    let input: Vec<u8> = [thousand; 32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut req = model.request().unwrap();
    req.set_input_bytes(0, &input).unwrap();
    req.run(QoS::Default).unwrap();
    for i in 0..2 {
        let mut out = [0_u8; 64];
        req.get_output_bytes(i, &mut out).unwrap();
        let want = match model.output(i).unwrap().name() {
            "smaller" => 0x1419, // 0.001
            "larger" => thousand,
            other => panic!("unexpected port {other}"),
        };
        assert_eq!(u16::from_le_bytes([out[0], out[1]]), want, "output {i}");
    }
}
