//! FlowMatchEulerDiscreteScheduler — port of the scheduler used by
//! LongCat-Video, originally
//! `longcat_video/modules/scheduling_flow_match_euler_discrete.py`
//! (itself a copy of the diffusers scheduler).
//!
//! Scope: only the paths the LongCat config actually exercises (shift=7.0,
//! `use_dynamic_shifting=False`, `invert_sigmas=False`, no Karras /
//! exponential / beta sigmas, no stochastic sampling, no per-token
//! timesteps). Other paths can be added later if a different config needs
//! them.

use candle_core::{DType, Device, Result, Tensor};

#[derive(Debug)]
pub struct FlowMatchEulerDiscreteScheduler {
    pub shift: f64,
    pub num_train_timesteps: usize,
    pub timesteps: Tensor,
    pub sigmas: Tensor,
    /// Cached host-side copy of `sigmas` so `step` can index without a
    /// per-step device round-trip. Matches diffusers' choice to keep the
    /// sigma table on CPU.
    sigmas_host: Vec<f32>,
    /// Cached host-side copy of `timesteps` for `index_for_timestep`.
    timesteps_host: Vec<f32>,
    step_index: Option<usize>,
}

pub const ORDER: usize = 1;

impl FlowMatchEulerDiscreteScheduler {
    /// Construct with the initial 1000-step sigma table (matches diffusers'
    /// constructor behavior so the scheduler is usable even without
    /// `set_timesteps`).
    pub fn new(shift: f64, num_train_timesteps: usize, device: &Device) -> Result<Self> {
        // timesteps = linspace(1, N, N)[::-1]
        // sigmas = timesteps / N  →  [1, (N-1)/N, ..., 1/N]
        let n = num_train_timesteps;
        let mut sigmas: Vec<f32> = (0..n)
            .map(|i| (n - i) as f32 / n as f32)
            .collect();
        // shifted sigmas: shift * s / (1 + (shift - 1) * s)
        apply_shift(&mut sigmas, shift);
        let timesteps: Vec<f32> = sigmas.iter().map(|&s| s * n as f32).collect();

        let sigmas_t = Tensor::from_vec(sigmas.clone(), &[n], device)?;
        let timesteps_t = Tensor::from_vec(timesteps.clone(), &[n], device)?;

        Ok(Self {
            shift,
            num_train_timesteps: n,
            timesteps: timesteps_t,
            sigmas: sigmas_t,
            sigmas_host: sigmas,
            timesteps_host: timesteps,
            step_index: None,
        })
    }

    /// Configure the schedule for `num_inference_steps` denoising steps.
    /// Pass `sigmas=Some(&[..])` to use a custom sigma list (length must
    /// equal `num_inference_steps`); otherwise the default linspace + shift
    /// transform is used.
    pub fn set_timesteps(
        &mut self,
        num_inference_steps: usize,
        sigmas_in: Option<&[f32]>,
        device: &Device,
    ) -> Result<()> {
        let n_train = self.num_train_timesteps;
        let shift = self.shift;

        // 1. Pick a starting sigma list.
        let mut sigmas: Vec<f32> = if let Some(s) = sigmas_in {
            if s.len() != num_inference_steps {
                candle_core::bail!(
                    "sigmas length {} must equal num_inference_steps {num_inference_steps}",
                    s.len()
                );
            }
            s.to_vec()
        } else {
            // sigma_max / sigma_min come from the post-shift sigmas built in `new`.
            // The diffusers code linspaces over timesteps (sigma * N) then divides
            // back by N — same as linspacing in sigma directly.
            let sigma_max = self.sigmas_host[0];
            let sigma_min = *self.sigmas_host.last().unwrap();
            linspace_f32(sigma_max, sigma_min, num_inference_steps)
        };

        // 2. Apply the (static) shift transform.
        apply_shift(&mut sigmas, shift);

        // 3. timesteps = sigmas * num_train_timesteps   (BEFORE appending terminal).
        let timesteps: Vec<f32> = sigmas.iter().map(|&s| s * n_train as f32).collect();

        // 4. Append terminal 0.0 to sigmas. (Pipeline iterates len(timesteps)
        //    steps so sigmas[i+1] is always in range.)
        sigmas.push(0.0);

        self.sigmas = Tensor::from_vec(sigmas.clone(), &[sigmas.len()], device)?;
        self.timesteps = Tensor::from_vec(timesteps.clone(), &[timesteps.len()], device)?;
        self.sigmas_host = sigmas;
        self.timesteps_host = timesteps;
        self.step_index = None;
        Ok(())
    }

    /// Apply the upstream `enhance_hf` schedule augmentation: keep all
    /// configured timesteps strictly greater than `tail_uniform_start`
    /// (default 500), then append a uniform-spaced tail of
    /// `num_tail_uniform_steps` timesteps from `tail_uniform_start` down
    /// to `tail_uniform_end` (default 0, endpoint excluded when 0).
    /// Mirrors `pipeline_longcat_video.py:984-993` and
    /// `pipeline_longcat_video_avatar.py:1327-1336`.
    ///
    /// Must be called *after* `set_timesteps`. Resets `step_index` so
    /// `step` can index into the new schedule. Sigmas are updated to
    /// `cat([timesteps / num_train_timesteps, zeros(1)])` to match the
    /// upstream `self.scheduler.sigmas = torch.cat([timesteps / 1000, ...])`.
    pub fn enhance_hf(
        &mut self,
        tail_uniform_start: f32,
        tail_uniform_end: f32,
        num_tail_uniform_steps: usize,
        device: &Device,
    ) -> Result<()> {
        // Filter to keep only timesteps strictly > tail_uniform_start.
        let mut new_ts: Vec<f32> = self
            .timesteps_host
            .iter()
            .copied()
            .filter(|&t| t > tail_uniform_start)
            .collect();

        // Append the uniform tail. numpy.linspace(start, end, n,
        // endpoint=(end != 0)) — when end is exactly 0, endpoint is
        // False (so the last value is one step before 0).
        let endpoint = tail_uniform_end != 0.0;
        let tail = if num_tail_uniform_steps == 0 {
            Vec::new()
        } else if num_tail_uniform_steps == 1 {
            vec![tail_uniform_start]
        } else if endpoint {
            let step =
                (tail_uniform_end - tail_uniform_start) / (num_tail_uniform_steps as f32 - 1.0);
            (0..num_tail_uniform_steps)
                .map(|i| tail_uniform_start + step * i as f32)
                .collect()
        } else {
            // endpoint=False: linspace excludes the final value.
            let step = (tail_uniform_end - tail_uniform_start) / num_tail_uniform_steps as f32;
            (0..num_tail_uniform_steps)
                .map(|i| tail_uniform_start + step * i as f32)
                .collect()
        };
        new_ts.extend(tail);

        // Rebuild sigmas: timesteps / num_train_timesteps, with a trailing 0.
        let n_train = self.num_train_timesteps as f32;
        let mut new_sigmas: Vec<f32> = new_ts.iter().map(|&t| t / n_train).collect();
        new_sigmas.push(0.0);

        self.timesteps = Tensor::from_vec(new_ts.clone(), new_ts.len(), device)?;
        self.sigmas = Tensor::from_vec(new_sigmas.clone(), new_sigmas.len(), device)?;
        self.timesteps_host = new_ts;
        self.sigmas_host = new_sigmas;
        self.step_index = None;
        Ok(())
    }

    /// One Euler step: `prev_sample = sample + (sigma_next - sigma) * model_output`.
    /// `timestep` is the scalar timestep value (as returned by iterating
    /// `self.timesteps`); it's used only to find the step index on the
    /// first call after `set_timesteps`.
    pub fn step(
        &mut self,
        model_output: &Tensor,
        timestep: f32,
        sample: &Tensor,
    ) -> Result<Tensor> {
        if self.step_index.is_none() {
            self.step_index = Some(self.index_for_timestep(timestep)?);
        }
        let i = self.step_index.unwrap();
        if i + 1 >= self.sigmas_host.len() {
            candle_core::bail!(
                "step called past end of schedule (step_index={i}, sigmas len={})",
                self.sigmas_host.len()
            );
        }

        let orig_dtype = model_output.dtype();
        let sample_f32 = sample.to_dtype(DType::F32)?;
        let model_f32 = model_output.to_dtype(DType::F32)?;
        let dt = (self.sigmas_host[i + 1] - self.sigmas_host[i]) as f64;
        let prev_sample = (sample_f32 + (model_f32 * dt)?)?;
        self.step_index = Some(i + 1);
        prev_sample.to_dtype(orig_dtype)
    }

    pub fn step_index(&self) -> Option<usize> {
        self.step_index
    }

    /// Diffusers' `index_for_timestep`: find the position of `timestep` in
    /// `self.timesteps`. If it appears at multiple positions, return the
    /// second (handles the inpainting "very-first-step" edge case).
    fn index_for_timestep(&self, timestep: f32) -> Result<usize> {
        let mut hits: Vec<usize> = Vec::new();
        for (i, &t) in self.timesteps_host.iter().enumerate() {
            if t == timestep {
                hits.push(i);
                if hits.len() >= 2 {
                    break;
                }
            }
        }
        match hits.len() {
            0 => candle_core::bail!(
                "timestep {timestep} not found in scheduler.timesteps (len={})",
                self.timesteps_host.len()
            ),
            1 => Ok(hits[0]),
            _ => Ok(hits[1]),
        }
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn apply_shift(sigmas: &mut [f32], shift: f64) {
    let shift = shift as f32;
    for s in sigmas.iter_mut() {
        *s = shift * *s / (1.0 + (shift - 1.0) * *s);
    }
}

/// numpy.linspace(start, stop, num) — inclusive on both ends.
fn linspace_f32(start: f32, stop: f32, num: usize) -> Vec<f32> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![start];
    }
    let step = (stop - start) / (num - 1) as f32;
    (0..num).map(|i| start + step * i as f32).collect()
}
