// Copyright 2026 LiveKit, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The models' spectrogram, computed with FFTs.
//!
//! A model holds its spectrogram as a convolution: a filter per frequency, each a windowed cosine
//! or sine, 514 × 512 multiplications for each of a step's 8 frames. An FFT gives the same numbers
//! for a fraction of that, so [`use_fft`] swaps the convolution for one.

use std::f64::consts::TAU;
use std::fmt;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use tract_onnx::prelude::*;
use tract_onnx::tract_core::internal::*;
use tract_onnx::tract_core::ops::cnn::{Conv, KernelFormat};
use tract_onnx::tract_core::ops::nn::DataFormat;

/// How far a filter's weight may be from the exact windowed cosine or sine. Trained models drift
/// up to 0.00006 from it (float rounding over many weight averages), which moves scores by about
/// as much.
const TOLERANCE: f64 = 2e-4;

/// Replaces every convolution of `model` that is a spectrogram. Any other one is left as it is, so
/// a model with another front end still runs, only without the saving.
pub(crate) fn use_fft(model: &mut TypedModel) -> TractResult<()> {
    let spectrograms: Vec<(usize, Spectrogram)> = model
        .nodes()
        .iter()
        .filter_map(|node| Some((node.id, Spectrogram::from_conv(model, node)?)))
        .collect();
    for (id, spectrogram) in spectrograms {
        let node = model.node(id);
        TypedModelPatch::replace_single_op(model, node, &node.inputs[..1], spectrogram)?
            .apply(model)?;
    }
    Ok(())
}

/// Windowed FFTs over `(1, 1, samples)`, one every `hop` samples, giving `(1, 2 × bins, frames)`:
/// each bin's real part, then each bin's imaginary part.
#[derive(Clone)]
struct Spectrogram {
    window: Arc<[f32]>,
    hop: usize,
    fft: Arc<dyn Fft<f32>>,
}

impl Spectrogram {
    /// The spectrogram a convolution computes, if it is one.
    fn from_conv(model: &TypedModel, node: &TypedNode) -> Option<Self> {
        let conv = node.op_as::<Conv>()?;
        let pool = &conv.pool_spec;
        let plain = conv.group == 1
            && conv.kernel_fmt == KernelFormat::OIHW
            && pool.data_format == DataFormat::NCHW
            && pool.rank() == 1
            && pool.input_channels == 1
            && pool.dilation(0) == 1
            && pool.padding.valid_dim(0, pool.stride(0) == 1);
        let audio = model.outlet_fact(node.inputs[0]).ok()?;
        let floats = [audio, &node.outputs[0].fact]
            .iter()
            .all(|fact| fact.datum_type == f32::datum_type());
        if !plain || !floats || audio.shape[0] != 1.to_dim() {
            return None;
        }
        let constant = |input: usize| -> Option<Vec<f32>> {
            let fact = model.outlet_fact(*node.inputs.get(input)?).ok()?;
            let plain = fact.konst.as_ref()?.try_as_plain_ram().ok()?;
            Some(plain.as_slice::<f32>().ok()?.to_vec())
        };
        if node.inputs.len() > 2 && constant(2)?.iter().any(|&bias| bias != 0.) {
            return None;
        }
        let window = window_of(&constant(1)?, pool.kernel_shape[0])?;
        Some(Self {
            hop: pool.stride(0),
            fft: FftPlanner::new().plan_fft_forward(window.len()),
            window: window.into(),
        })
    }

    fn bins(&self) -> usize {
        self.window.len() / 2 + 1
    }
}

/// The window that `filters` (the cosine rows, then the sine rows, `size` weights each) were made
/// with, or `None` if they aren't a windowed Fourier basis.
fn window_of(filters: &[f32], size: usize) -> Option<Vec<f32>> {
    let bins = size / 2 + 1;
    if !size.is_multiple_of(2) || filters.len() != 2 * bins * size {
        return None;
    }
    let (real, imaginary) = filters.split_at(bins * size);
    // the angles repeat, so `size` of them cover every filter
    let circle: Vec<(f64, f64)> = (0..size)
        .map(|i| (TAU * i as f64 / size as f64).sin_cos())
        .collect();
    let weights = |bin: usize, t: usize| {
        let (sin, cos) = circle[bin * t % size];
        let at = bin * size + t;
        (f64::from(real[at]), f64::from(imaginary[at]), cos, -sin)
    };
    // every filter carries the window; their average is closer to it than any one of them
    let window: Vec<f64> = (0..size)
        .map(|t| {
            let sum: f64 = (0..bins)
                .map(|bin| {
                    let (re, im, cos, sin) = weights(bin, t);
                    re * cos + im * sin
                })
                .sum();
            sum / bins as f64
        })
        .collect();
    let is_fourier = (0..bins).all(|bin| {
        window.iter().enumerate().all(|(t, w)| {
            let (re, im, cos, sin) = weights(bin, t);
            (re - w * cos).abs() <= TOLERANCE && (im - w * sin).abs() <= TOLERANCE
        })
    });
    is_fourier.then(|| window.into_iter().map(|w| w as f32).collect())
}

impl fmt::Debug for Spectrogram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Spectrogram")
            .field("size", &self.window.len())
            .field("hop", &self.hop)
            .finish()
    }
}

/// The FFT follows from the window's length, so it needs no comparing.
impl PartialEq for Spectrogram {
    fn eq(&self, other: &Self) -> bool {
        self.hop == other.hop && self.window == other.window
    }
}

/// `window_of` never lets a NaN through, so a window always equals itself.
impl Eq for Spectrogram {}

impl Op for Spectrogram {
    fn name(&self) -> StaticName {
        "Spectrogram".into()
    }

    op_as_typed_op!();
}

impl EvalOp for Spectrogram {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let audio = args_1!(inputs);
        let audio = audio.try_as_plain_ram()?.as_slice::<f32>()?;
        let bins = self.bins();
        let frames = audio.windows(self.window.len()).step_by(self.hop);
        let count = frames.len();
        let mut output = vec![0f32; 2 * bins * count];
        let (real, imaginary) = output.split_at_mut(bins * count);
        let mut spectrum = vec![Complex::default(); self.window.len()];
        let mut scratch = vec![Complex::default(); self.fft.get_inplace_scratch_len()];
        for (frame, samples) in frames.enumerate() {
            for ((value, sample), weight) in spectrum.iter_mut().zip(samples).zip(&*self.window) {
                *value = Complex::new(sample * weight, 0.);
            }
            self.fft.process_with_scratch(&mut spectrum, &mut scratch);
            for (bin, value) in spectrum[..bins].iter().enumerate() {
                real[bin * count + frame] = value.re;
                imaginary[bin * count + frame] = value.im;
            }
        }
        Ok(tvec!(
            Tensor::from_shape(&[1, 2 * bins, count], &output)?.into_tvalue()
        ))
    }
}

impl TypedOp for Spectrogram {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let samples = inputs[0].shape[2].clone();
        let frames = (samples - self.window.len()) / self.hop + 1;
        Ok(tvec!(f32::fact(dims!(1, 2 * self.bins(), frames))))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: usize = 16;

    /// A lopsided window, so a mixed up order of samples shows.
    fn window() -> Vec<f32> {
        (0..SIZE).map(|t| 0.1 + t as f32 / 32.).collect()
    }

    fn filters(window: &[f32]) -> Vec<f32> {
        let part = |f: fn(f64) -> f64| {
            (0..=SIZE / 2).flat_map(move |bin| {
                window.iter().enumerate().map(move |(t, &w)| {
                    let angle = TAU * (bin * t) as f64 / SIZE as f64;
                    (f64::from(w) * f(angle)) as f32
                })
            })
        };
        part(f64::cos).chain(part(|a| -a.sin())).collect()
    }

    #[test]
    fn finds_the_window_of_slightly_drifted_filters() {
        let mut filters = filters(&window());
        for (i, weight) in filters.iter_mut().enumerate() {
            *weight += if i % 2 == 0 { 5e-5 } else { -5e-5 };
        }
        let found = window_of(&filters, SIZE).unwrap();
        for (found, exact) in found.iter().zip(window()) {
            assert!((found - exact).abs() < 1e-4, "{found} vs {exact}");
        }
    }

    #[test]
    fn leaves_other_filters_alone() {
        let mut changed = filters(&window());
        changed[SIZE * 3 + 5] += 0.01;
        assert_eq!(window_of(&changed, SIZE), None);
        changed[SIZE * 3 + 5] = f32::NAN;
        assert_eq!(window_of(&changed, SIZE), None);
        // one frequency short
        let short = &filters(&window())[SIZE..];
        assert_eq!(window_of(short, SIZE), None);
    }

    #[test]
    fn gives_what_the_convolution_gives() {
        let (window, hop) = (window(), 5);
        let filters = filters(&window);
        let audio: Vec<f32> = (0..47).map(|i| ((i * i) as f32 * 0.37).sin()).collect();
        let spectrogram = Spectrogram {
            hop,
            fft: FftPlanner::new().plan_fft_forward(SIZE),
            window: window.into(),
        };
        let input = Tensor::from_shape(&[1, 1, audio.len()], &audio).unwrap();
        let fact = spectrogram
            .output_facts(&[&f32::fact(input.shape())])
            .unwrap();
        let output = spectrogram
            .eval_out_of_plan(tvec!(input.into_tvalue()))
            .unwrap()
            .unwrap();
        assert_eq!(fact[0].shape.as_concrete(), Some(output[0].shape()));
        let output = output[0].try_as_plain_ram().unwrap();
        let expected = filters.chunks(SIZE).flat_map(|filter| {
            (audio.windows(SIZE).step_by(hop))
                .map(move |frame| frame.iter().zip(filter).map(|(a, b)| a * b).sum::<f32>())
        });
        let output = output.as_slice::<f32>().unwrap();
        assert_eq!(output.len(), 18 * 7);
        for (got, want) in output.iter().zip(expected) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
    }

    #[test]
    fn replaces_the_spectrogram_of_a_trained_model() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/hey_livekit.onnx");
        let mut model = tract_onnx::onnx()
            .model_for_path(path)
            .unwrap()
            .into_typed()
            .unwrap();
        use_fft(&mut model).unwrap();
        let replaced = (model.nodes().iter()).filter(|node| node.op_is::<Spectrogram>());
        assert_eq!(replaced.count(), 1);
    }
}
