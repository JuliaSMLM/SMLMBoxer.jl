# SMLMBoxer.jl API Reference

Particle/blob detection in SMLM image stacks using difference-of-Gaussians filtering with GPU acceleration and sCMOS variance-weighted filtering support.

## Exports

**Total exports:** 6
- `getboxes` - Main detection function
- `BoxerConfig` - Configuration struct for detection parameters
- `BoxesInfo` - Metadata struct returned alongside ROIBatch
- `recommend_batch_size` - Memory-aware batch sizing utility
- `ROIBatch` - Re-exported from SMLMData.jl
- `SingleROI` - Re-exported from SMLMData.jl

Note: `SMLMBoxer.api()` is available but not exported to avoid conflicts with other JuliaSMLM packages.

## Key Concepts

### Difference of Gaussians (DoG) Filtering
Detects blob-like features by subtracting two Gaussian-blurred versions of the image:
- **sigma_small**: Matches PSF size
- **sigma_large**: Suppresses background (typically 2× sigma_small)
- **minval**: Intensity threshold after filtering. Its default of 0 keeps the local maxima of the noise
  too, hundreds of boxes per 128 × 128 frame of background alone

### PSF-Aware Detection (Recommended)
Specify physical PSF parameters (in microns), automatically converted to filter settings:
- **psf_sigma**: PSF sigma in microns (e.g., 0.13 for 130nm PSF)
- **min_photons**: Total photon threshold (automatically converted to DoG intensity threshold)

### Variance-Weighted Filtering (sCMOS)
When `SCMOSCamera` is provided, implements SMITE-style inverse variance weighting:
- Each pixel weighted by `gaussian_kernel / variance`, with
  `variance = (readnoise / qe)^2` in photons² for PSF-aware detection,
  or `(readnoise / gain)^2` in ADU² for direct parameters (gain in e⁻/ADU)
- Low-noise pixels: high weight (strong detection influence)
- High-noise pixels: low weight (reduced false positives)
- CPU: two one-dimensional passes per frame, frames shared among the threads. GPU: a
  KernelAbstractions.jl kernel. The two agree to Float32 rounding

### GPU Acceleration and Scheduling
- Standard DoG: NNlib on CPU, KernelAbstractions kernel on GPU. On 500 frames at
  256×256, IdealCamera GPU throughput is 13,805 images/s versus 876 with 32 CPU threads,
  measured on AMD Ryzen 9 5950X / NVIDIA RTX 4090 with SMLMBoxer 0.4.0, CUDA.jl 6.5.0
  and KernelAbstractions 0.10.4
- Variance-weighted: two one-dimensional passes on CPU, KernelAbstractions kernel on GPU
- Multi-GPU support: polling selects the eligible GPU with the most free memory; the caller's
  active GPU is the same after the call

GPU support is NVIDIA only through CUDA.jl. AMD or Intel GPUs, or no GPU, use
the CPU under `:auto` and raise `GPU backend requested but CUDA is not functional`
under `:gpu`. Reactant loads beside SMLMBoxer after removal of the conflicting cuDNN
dependency; SMLMBoxer does not use Reactant or need setup for it.

**Unified GPU retry loop** handles multi-process contention:
1. Check that one frame, including the 1.5x safety margin, fits at least one visible GPU's
   total memory. If none can hold it, `:gpu` errors and `:auto` warns and uses the CPU
   at once
2. Poll all GPUs via NVML without creating CUDA contexts for sufficient free memory
   and low utilization. When NVML cannot report a GPU's memory, ask CUDA for it
3. Acquire GPU context and run processing
4. On GPU memory errors or an unavailable device (including context-creation races):
   try to release memory via `GC.gc(false)`, `CUDA.reclaim()` and
   `release_gpu_memory()`. Halve the failed batch's frame
   cap and retry immediately; only after a single-frame failure re-poll with the
   remaining timeout
5. On any other GPU failure: try to release memory; under `:auto`, warn and use the CPU
   at once; under `:gpu`, raise the original error at once
6. On timeout: `:auto` falls back to CPU, `:gpu` errors with the failed batch size and
   memory need
7. On success: release explicitly freed GPU memory without full garbage collection

**Backend modes:**
- `:cpu` - Always CPU, no GPU involvement
- `:gpu` - Require GPU, retry GPU memory errors and an unavailable device until
  `gpu_timeout` (default: Inf); error on timeout; raise any other error at once
- `:auto` - Try GPU, retry GPU memory errors and an unavailable device until
  `auto_timeout` (default: 300s), then use the CPU; any other GPU failure uses the CPU
  at once

**Wait progress callback:**
```julia
config = BoxerConfig(
    psf_sigma=0.13,
    backend=:auto,
    on_wait=(elapsed, available, required) -> @info "Waiting for GPU" elapsed available required
)
```

## Configuration

### `BoxerConfig`


Images must be finite 2D images or 3D `(rows, cols, frames)` stacks, with each image
dimension at least `boxsize`. Unsupported dimensions and undersized images raise
`ArgumentError` before filtering. A zero-frame stack returns an empty `ROIBatch`
and `BoxesInfo` (CPU, zero batches). NaN/Inf outside the dead pixels of an `SCMOSCamera` raise
`ArgumentError` with the count and first `(row, col, frame)`, including under `:auto`; integers skip the scan.

In an `SCMOSCamera`, a 0 or `NaN` in the `gain` or the `qe` map, or an `offset` or `readnoise` that is not
finite, marks a dead pixel: it gets no weight in the filter, whatever the image holds there, NaN and Inf
included. Any other `gain` or, in a map, `qe` that is not finite and positive counts as such a mark. Mark a
pixel in the gain map if GaussMLE is to leave it out of a fit too, as it does from version 0.5.0 on. Nothing
is detected where dead pixels leave less than a quarter of the narrow Gaussian's weight. Their number is
named once per camera; a camera with nothing else raises `ArgumentError`. At every other pixel `readnoise`
must be strictly positive, and with `psf_sigma` a `qe` given as one number must be finite and strictly
positive. Errors name the field and affected pixel count.
A noise-free readout should use `IdealCamera` with the image in photons.

With an `SCMOSCamera`, the PSF-aware path (`psf_sigma`/`min_photons`) detects in
photons per pixel: `(adu - offset) * gain / qe`, with variance `(readnoise / qe)^2`
in photons². Offset, gain and QE may each be scalar or maps. The threshold uses effective gain 1 and the
variance-weighted reference response to `min_photons` photons (uniform variance).
Conversion runs on an owned batch copy on its device. ROI pixels are still cut
from the caller's ADU image and retain the supplied camera and coordinate convention.
The direct interface (`sigma_small`, `sigma_large`, `minval`) filters the image as
given with `(readnoise / gain)^2` in ADU²; `minval` stays in those image units.

With an `SCMOSCamera`, `min_photons` counts photons before the quantum efficiency, while a
GaussMLE fit of the boxes reports photoelectrons, in a field also called `photons`. To put the
threshold at `N` photoelectrons, give `min_photons = N / qe`; with a QE map use its median, and
the threshold in photoelectrons then follows the local QE.


Use the `BoxerConfig` keyword constructor. It converts values to field types before
validation, including `boxsize=9.0` and `Int32` numeric fields. `min_photons` defaults to `nothing` and
requires `psf_sigma`; when `psf_sigma` is given and `min_photons` omitted, the config
stores **500.0**. Both must be finite, `psf_sigma > 0` and `min_photons >= 0`. PSF-aware detection requires a
camera whose pixels are square and of one size to within 5%; the x pixel size is used.
Other cameras can use `sigma_small`/`sigma_large` in pixels with the direct interface.

Direct sigmas must be finite with `0 < sigma_small < sigma_large`, and `minval` below Inf; with `psf_sigma`
these three are not used and not checked. `boxsize >= 1`, `overlap` must be finite,
`backend` must be `:cpu`, `:gpu` or `:auto`, and both `auto_timeout` and `gpu_timeout`
must be >= 0 (Inf allowed). `on_wait` is a function or `nothing`.
Invalid parameters raise `ArgumentError` naming the field and value.


Configuration struct for ROI detection parameters. Its keyword constructor validates
parameters and resolves the PSF-aware photon default. Default keyword values:

```julia
BoxerConfig(
    # PSF-aware interface (recommended)
    psf_sigma = nothing,         # PSF sigma in microns
    min_photons = nothing,       # 500.0 when psf_sigma is set

    # Advanced interface (direct control)
    sigma_small = 1.0,           # Small Gaussian sigma in pixels
    sigma_large = 2.0,           # Large Gaussian sigma in pixels
    minval = 0.0,                # DoG intensity threshold

    # Box parameters
    boxsize = 7,                # ROI size in pixels
    overlap = 2.0,              # Local-maximum window is max(3, ⌊boxsize - overlap⌋)

    # Backend parameters
    backend = :auto,            # :cpu, :gpu, or :auto
    auto_timeout = 300.0,       # Max wait for GPU in :auto mode
    gpu_timeout = Inf,          # Max wait in :gpu mode
    on_wait = nothing,          # Optional wait progress callback
)
```

**Usage:**
```julia
# PSF-aware (recommended)
config = BoxerConfig(psf_sigma=0.13, min_photons=500.0, boxsize=11)

# Advanced (direct control)
config = BoxerConfig(sigma_small=1.5, sigma_large=3.0, minval=10.0)

# GPU-specific
config = BoxerConfig(psf_sigma=0.13, backend=:gpu, gpu_timeout=60.0)
```

## Core Function

### `getboxes` - Two Calling Conventions

**Config-based (recommended for reusable settings):**
```julia
getboxes(imagestack, camera, config::BoxerConfig) -> (ROIBatch, BoxesInfo)
```

**Kwargs-based (convenient for one-off calls):**
```julia
getboxes(imagestack, camera=nothing; kwargs...) -> (ROIBatch, BoxesInfo)
```

Both conventions are equivalent - kwargs are forwarded to a BoxerConfig internally.

Main detection function. Applies DoG filtering, finds local maxima, extracts ROI patches.
Image (rows, columns) must match the camera pixel edges, or `DimensionMismatch` is raised.
Crop the camera together with the image. Odd and even box sizes share the corner rule
`clamp(center - (boxsize - 1) ÷ 2, 1, image_size - boxsize + 1)` on each axis.
After clamping, keep the brightest filtered detection per corner and frame.

**Arguments:**
- `imagestack::AbstractArray{<:Real}` - Input image stack (2D or 3D)
- `camera::Union{AbstractCamera,Nothing}` - Camera object (IdealCamera or SCMOSCamera)
- `config::BoxerConfig` - Configuration struct (config-based convention)

**Kwargs (kwargs-based convention):**

*PSF-Aware Interface (Recommended):*
- `psf_sigma::Real` - PSF sigma in microns, the unit of the camera's pixel edges (requires camera
  for pixel size conversion). Outside 0.09 to 100 pixels, most likely a unit mix-up: `ArgumentError`;
  below 0.3 pixel a warning
- `min_photons::Union{Real,Nothing}` - Photon threshold (default: nothing; 500.0 with psf_sigma). A noise-free,
  pixel-integrated Gaussian centered on a pixel just reaches the threshold at this
  count. See `BoxerConfig` for subpixel-position effects.

*Advanced Interface (Direct Control):*
- `sigma_small::Real` - Small Gaussian sigma in pixels (default: 1.0)
- `sigma_large::Real` - Large Gaussian sigma in pixels (default: 2.0)
- `minval::Real` - DoG intensity threshold, in the image's units (default: 0.0, which keeps noise maxima)

*Other Parameters:*
- `boxsize::Int` - ROI size in pixels, odd or even (default: 7)
- `overlap::Real` - pixels (default 2.0). Local maxima are found in a square window of k =
  max(3, ⌊boxsize − overlap⌋) pixels, so two detections in one frame are at least ⌈k/2⌉
  pixels apart along x or y. A larger `overlap` lets detections sit closer together. This is
  not a bound on box overlap: with the defaults, neighboring boxes can share 4 rows or
  columns.
- `backend::Symbol` - Compute backend: `:cpu`, `:gpu`, or `:auto` (default: `:auto`)
  - `:cpu` - Always use CPU
  - `:gpu` - Require GPU, wait for memory if needed (waits forever by default)
  - `:auto` - Try GPU with timeout, fall back to CPU if memory unavailable
- `auto_timeout::Real` - Max seconds to wait for GPU in `:auto` mode (default: 300.0)
- `gpu_timeout::Real` - Max seconds to wait in `:gpu` mode (default: Inf)
- `on_wait::Function` - Optional callback `(elapsed, available, required) -> nothing` for wait progress

**Returns:** Tuple of `(ROIBatch, BoxesInfo)`

`ROIBatch` with fields:
- `data` - ROI stack (boxsize × boxsize × n_rois)
- `x_corners` - Vector of x (column) corner positions
- `y_corners` - Vector of y (row) corner positions
- `frame_indices` - Vector of frame indices for each ROI: position in the stack given, from 1
- `camera` - The camera given; without one, an IdealCamera with 1 μm pixels (positions in pixels, no
  offset, gain or read noise for a fit)
- `roi_size` - Size of each ROI (square)

`BoxesInfo` with fields:
- `backend` - Compute backend used (`:gpu` or `:cpu`)
- `elapsed_s` - Wall time in seconds
- `device_id` - GPU device ID (0-based), or -1 for CPU
- `n_rois` - Number of ROIs detected
- `batch_size` - Frames per batch during processing
- `n_batches` - Number of batches processed
- `memory_per_batch` - Estimated memory per batch in bytes

### `recommend_batch_size(height, width; backend=:auto, memory_fraction=0.8) -> Int`

Returns the recommended maximum number of frames to load at once given memory constraints.

Use this when processing very large datasets to determine optimal chunk size before calling `getboxes()`.

**Arguments:**
- `height::Int` - Image height in pixels
- `width::Int` - Image width in pixels
- `backend::Symbol` - Compute backend: `:cpu`, `:gpu`, or `:auto` (default: `:auto`)
- `memory_fraction::Real` - Fraction of free memory to use, above 0 and at most 1 (default: 0.8)

**Returns:** Maximum recommended number of frames to load at once

**Memory Model:**
This helper uses the standard DoG estimate of 6× the raw image size.
`getboxes` budgets 8× for direct sCMOS and 9× for PSF-aware sCMOS, including an
owned photon copy, and batches the call using that estimate:
- Input imagestack
- Filtered stack (DoG output)
- Local maxima detection intermediates
- Coordinate arrays
- Box extraction workspace
- Broadcast temporaries

**Example:**
```julia
using SMLMBoxer

# Check how many 512×512 frames to load at once
max_frames = recommend_batch_size(512, 512)
println("Load up to $max_frames frames at a time")

# Load and process in chunks
for chunk_start in 1:max_frames:total_frames
    chunk_end = min(chunk_start + max_frames - 1, total_frames)
    imagestack = load_frames(chunk_start:chunk_end)
    (roi_batch, info) = getboxes(imagestack, camera; psf_sigma=0.13)
    roi_batch.frame_indices .+= chunk_start - 1
    # ... process results
end
```

## Re-Exported Types

### `ROIBatch` (from SMLMData.jl)
Container for multiple ROIs from particle detection. Supports iteration and indexing.

```julia
# Iteration
for roi in roi_batch
    # roi is a SingleROI with .data, .corner, .frame_idx
    process(roi.data)
end

# Indexing
roi = roi_batch[1]  # Returns SingleROI
```

### `SingleROI` (from SMLMData.jl)
Individual ROI: image patch, corner (x, y) = (column, row) in camera pixels (1-based), and
frame index. Calibration stays on the batch (`roi_batch.camera`, full image).

## Common Workflows

### PSF-Aware Detection (Recommended)
```julia
using SMLMBoxer, SMLMData

# Create camera with physical pixel size (100nm pixels)
camera = IdealCamera(1:256, 1:256, 0.1f0)

# Config-based (recommended for reusable settings)
config = BoxerConfig(psf_sigma=0.13, min_photons=500.0, boxsize=11)
(roi_batch, info) = getboxes(imagestack, camera, config)

# OR kwargs-based (convenient for one-off calls)
(roi_batch, info) = getboxes(imagestack, camera;
    psf_sigma = 0.13,        # 130nm PSF in microns
    min_photons = 500.0,     # Minimum 500 photons
    boxsize = 11)

# Access results
n_detections = length(roi_batch.x_corners)
boxes = roi_batch.data              # 11×11×n ROI patches
positions_x = roi_batch.x_corners   # Column positions
positions_y = roi_batch.y_corners   # Row positions
frames = roi_batch.frame_indices

# Check processing info
println("Backend: ", info.backend)
println("Elapsed: ", info.elapsed_s * 1000, " ms")
```

### sCMOS Variance-Weighted Detection
```julia
using SMLMData

# Create sCMOS camera with readnoise map (Float32 for type consistency)
readnoise_map = Float32.(load_readnoise_calibration("camera_calib.mat"))
camera = SCMOSCamera(256, 256, 0.1f0, readnoise_map)

# Variance-weighted detection (automatically enabled)
(roi_batch, info) = getboxes(imagestack, camera;
    psf_sigma = 0.13,
    min_photons = 300.0,  # Lower threshold possible with noise weighting
    backend = :auto)      # GPU with CPU fallback
```

### Advanced: Direct Parameter Control
```julia
# Expert mode: bypass PSF-aware interface

# Config-based
config = BoxerConfig(sigma_small=1.5, sigma_large=3.0, minval=10.0, boxsize=9, overlap=1.5)
(roi_batch, info) = getboxes(imagestack, camera, config)

# OR kwargs-based
(roi_batch, info) = getboxes(imagestack, camera;
    sigma_small = 1.5,   # Custom filter sigma (pixels)
    sigma_large = 3.0,
    minval = 10.0,       # Direct intensity threshold
    boxsize = 9,
    overlap = 1.5)
```

### Processing Individual ROIs
```julia
(roi_batch, info) = getboxes(imagestack, camera; psf_sigma=0.13)

# Iterate over ROIs
for roi in roi_batch
    # SingleROI fields:
    # - roi.data: Image patch
    # - roi.corner: (x, y) corner position
    # - roi.frame_idx: Frame index

    fit_gaussian(roi.data)
end

# Direct indexing
first_roi = roi_batch[1]
```

## Internal Functions (Not Exported)

These functions are documented but not part of the public API. Use at your own risk as they may change.

**Filtering:**
- `dog_filter(imagestack, args)` - Apply DoG filter (routes to standard or variance-weighted)
- `dog_filter_variance_weighted(imagestack, σ_small, σ_large, args)` - Variance-weighted DoG
- `convolve(imagestack, kernel; use_gpu)` - NNlib on CPU, KernelAbstractions on GPU
- `convolve_variance_weighted(imagestack, variance_map, σ, use_gpu)` - Variance-weighted: two passes on CPU, KernelAbstractions on GPU
- `gaussian_2d(sigma, kernelsize)` - Create 2D Gaussian kernel
- `dog_kernel(sigma_small, sigma_large)` - Create DoG kernel

**Local Maxima Detection:**
- `findlocalmax(imagestack, kernelsize; minval, use_gpu)` - Find local maximum coordinates
- `genlocalmaximage(imagestack, kernelsize; minval, use_gpu)` - Generate local max image

**Coordinate Processing:**
- `maxima2coords(imagestack)` - Convert non-zero pixels to coordinates
- `removeoverlap(coords, args)` - Remove overlapping detections

**Box Extraction:**
- `getboxstack(imagestack, coords, args)` - Extract ROI patches at coordinates
- `fillbox!(box, imagestack, row, col, im, boxsize)` - Fill single ROI patch

**Helper Functions:**
- `get_pixel_size(camera)` - Extract pixel size from camera
- `photons_to_dog_threshold(min_photons, psf_sigma)` - Convert photon threshold to DoG threshold
- `get_variance_map(camera, imagesize)` - Compute variance map from camera
- `reshape_for_flux(arr)` - Reshape array for NNlib convolution

## Algorithm Details

### Detection Pipeline
1. **Filtering**: Apply DoG filter (standard or variance-weighted based on camera type)
2. **Local Maxima**: Find peaks above threshold using max pooling
3. **Overlap Removal**: Of two equal maxima less than `cld(k, 2)` pixels apart along both
   axes, the earlier detection is kept
4. **Box Extraction**: Clamp corners and retain one box per corner and frame,
   keeping the brightest filtered detection
5. **ROIBatch Construction**: Package results with camera calibration

### PSF-Aware Parameter Conversion
When `psf_sigma` (microns) is provided:
```julia
# Convert to pixels
psf_sigma_pixels = psf_sigma / pixel_size

# Automatic filter sizing
sigma_small = 1.0 × psf_sigma_pixels  # Match PSF
sigma_large = 2.0 × psf_sigma_pixels  # Background suppression

# Photon threshold → DoG intensity threshold
# P[i,j] is the integral over pixel (i,j) of a unit-photon Gaussian centered on a pixel.
# Ks, Kl are the actual normalized small and large Gaussian kernels of this path.
minval = min_photons * effective_gain * (sum(Ks .* P_small) - sum(Kl .* P_large))
# effective_gain: 1; PSF-aware sCMOS images are converted to photons per pixel first
```

The standard kernels come from `dog_kernel_pair`, with common odd size at least
`ceil(4 * sigma_large)`. The sCMOS reference uses uniform variance and its actual
windows, each with half-width `ceil(3 * sigma)`. A width above a whole number by at most 1e-4 of its
size counts as that number, so the camera's rounding does not decide the size. Pixel integrals use numerical
quadrature accurate to 1e-4 relative; no empirical DoG factor is used.
At PSF sigma 1.35 pixels, the response is about 0.547 (standard) or 0.581 (sCMOS)
times `N / (2π * (sqrt(2) * 1.35)^2)`. A noise-free spot of `min_photons` photons
centered on a pixel just reaches the threshold. See `BoxerConfig` for
subpixel-position effects. Noise and varying calibration affect real detections.

### Variance-Weighted Convolution
For sCMOS cameras with readnoise map:
```julia
# PSF-aware sCMOS (each calibration may be scalar or a map):
input = (adu .- offset) .* gain ./ qe
variance = (readnoise ./ qe).^2  # photons²
# Direct parameters instead keep input = adu and variance = (readnoise ./ gain).^2
# At each pixel (i,j):
weightsum = sum(gaussian_weight / variance[ii,jj] * input[ii,jj])
varsum = sum(gaussian_weight / variance[ii,jj])
output[i,j] = weightsum / varsum
```

The weights use the read noise only, not the shot noise of background and signal.

## Performance Notes

- **GPU Memory Management**: Automatically batches frames if image stack exceeds GPU memory
- **Type Stability**: All inputs converted to Float32 at entry point
- **Multi-GPU NVML Polling**: Checks free memory, process contention, and compute
  utilization via NVML without creating CUDA contexts. When NVML cannot report a GPU's
  memory, SMLMBoxer asks CUDA for it. The eligible GPU with the most free memory wins.
- **Contention-Safe Retry**: GPU memory errors and an unavailable device are retried until
  the timeout. Any other GPU failure uses the CPU at once under `:auto`, or raises the
  original error at once under `:gpu`. Each failed attempt tries to release memory;
  cleanup errors cannot mask the original error or prevent CPU fallback.
- **Memory Pool Release**: Explicitly frees owned GPU arrays within each batch, including
  on errors. Successful calls synchronize, purge caches and trim the pool without full
  garbage collection from CUDA.jl 6.2, when `RECLAIM_PURGE` became available and the
  default `reclaim()` started running a full GC. CUDA.jl 5, 6.0 and 6.1 use their GC-free
  `CUDA.reclaim()`. Failed attempts use `GC.gc(false)`, `CUDA.reclaim()` and
  `release_gpu_memory()`. Release after a short call takes about 0.02 ms on the
  RTX 4090; returning 2 GiB to the driver takes about 42 ms.
- **Jittered Backoff**: NVML polling uses jittered sleep intervals to avoid thundering herd when multiple processes compete for GPUs.
- **sCMOS Filter on the CPU**: The weighted sums over the square window are done as two
  one-dimensional passes, so the time grows with the window's width, not its area
- **Typical Speedup**: A warmed-up 256×256×10 GPU call takes about 0.75 ms in 0.4.0,
  down from about 57 ms in 0.3.4 on the RTX 4090 (medians of 0.73–0.84 ms across
  CUDA.jl 6.4.2 and 6.5.0). In 0.4.0 the GPU won from one frame at every size tested (128,
  256 and 512 px), with either camera path and either one or 32 CPU threads on the
  AMD Ryzen 9 5950X. On 500 frames at 256×256, GPU throughput is 13,805 images/s with
  an IdealCamera and 10,643 with an SCMOSCamera, versus 876 and 76 with 32 CPU threads
  (76 is before 0.4.1, which made the sCMOS filter on the CPU many times faster),
  measured with CUDA.jl 6.5.0 and KernelAbstractions 0.10.4.
