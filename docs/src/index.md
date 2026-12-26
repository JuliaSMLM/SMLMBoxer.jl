```@meta
CurrentModule = SMLMBoxer
```

# SMLMBoxer.jl

SMLMBoxer.jl is a high-performance Julia package for detecting particles and blobs in single molecule localization microscopy (SMLM) image stacks. It uses Difference of Gaussians (DoG) filtering optimized for blob detection with GPU acceleration support.

## Features

- **PSF-Aware Detection**: Automatic parameter tuning based on PSF characteristics and photon thresholds
- **GPU Acceleration**: NVIDIA GPUs through CUDA.jl and KernelAbstractions kernels (NNlib on CPU) for fast processing of large image stacks
- **Variance-Weighted Filtering**: sCMOS pixels are weighted by the inverse of their read-noise variance
- **ROIBatch Integration**: Seamless integration with SMLMData.jl coordinate system
- **Flexible Interface**: Both user-friendly PSF-aware and expert-level direct control modes
- **KernelAbstractions Kernels**: filtering and pooling on the GPU

## Installation

```julia
using Pkg
Pkg.add(["SMLMBoxer", "SMLMData"])  # SMLMData has the camera types
```

For development version:

```julia
using Pkg
Pkg.add(url="https://github.com/JuliaSMLM/SMLMBoxer.jl")
```

## GPU Support

| Hardware | `backend = :auto` | `backend = :gpu` |
|---|---|---|
| NVIDIA GPU with a working CUDA.jl | GPU, CPU if it cannot run | GPU |
| AMD or Intel GPU, or no GPU | CPU | error: `GPU backend requested but CUDA is not functional` |

`Pkg.add("SMLMBoxer")` is the whole install for CPU and GPU. CUDA.jl comes with it.

AMD GPUs are not supported yet. The GPU path uses CUDA.jl and needs an NVIDIA GPU;
on a machine with an AMD GPU, `:auto` runs on the CPU. AMDGPU.jl can be installed and
loaded beside SMLMBoxer (resolving CUDA 6.5.0 and KernelAbstractions 0.10.4), but
SMLMBoxer does not use it. The kernels use KernelAbstractions, which an AMD backend
would build on; no AMD backend exists in this release.

SMLMBoxer does not use Reactant and needs no setup for it. Removing the cuDNN dependency
removed the library clash with Reactant's bundled copy, so both packages load in one
process. Tested with Reactant 0.2.304 and KernelAbstractions 0.9.45, with CUDA 6.2.2
(what a fresh install resolves) on Julia 1.13.0 and with CUDA 5.11.3 on Julia 1.12.6
and 1.13.0; `getboxes` with `backend = :gpu` returned the same boxes as the CPU.
Such an environment resolves KernelAbstractions 0.9 and the CUDA version Reactant
allows; SMLMBoxer accepts both. When Reactant first used the RTX 4090 it reserved
17.6 GiB of the card's 24 GB for its own allocator, so `getboxes` in that process has
less GPU memory available.

```julia
using Pkg
Pkg.add(["SMLMBoxer", "Reactant"])
using SMLMBoxer, Reactant
```

## Quick Start

### Basic Detection with IdealCamera

```julia
using SMLMBoxer, SMLMData

# Create camera (256×256 pixels, 100nm pixel size)
camera = IdealCamera(1:256, 1:256, 0.1f0)

# Detect particles using PSF-aware interface
(roi_batch, info) = getboxes(imagestack, camera;
    psf_sigma = 0.13,      # PSF sigma in microns (130 nm)
    min_photons = 500.0,   # Minimum photon count threshold
    boxsize = 11)          # ROI size in pixels

# Access results
boxes = roi_batch.data              # (11 × 11 × n_rois) array
x_corners = roi_batch.x_corners     # x (column) positions
y_corners = roi_batch.y_corners     # y (row) positions
frames = roi_batch.frame_indices    # frame numbers: position in the stack given, from 1

# Iterate over detected ROIs
for roi in roi_batch
    # Each roi is a SingleROI with .data, .corner, .frame_idx
    process(roi.data)
end
```

### sCMOS Detection with Variance Weighting

```julia
using SMLMBoxer, SMLMData

# Create sCMOS camera with per-pixel readnoise map
camera = SCMOSCamera(
    256, 256,           # dimensions
    0.1f0,              # pixel size (μm) - Float32 to match readnoise_map
    readnoise_map,      # per-pixel readnoise (e⁻)
    offset = 100.0f0,
    gain = 2.0f0
)

# Automatically uses variance-weighted filtering
(roi_batch, info) = getboxes(imagestack, camera;
    psf_sigma = 0.13,
    min_photons = 500.0,
    backend = :auto)    # GPU with CPU fallback
```

## How It Works

The `getboxes()` function implements a multi-stage blob detection pipeline:

1. **Difference of Gaussians (DoG) Filtering**: Convolves the image with the difference of two Gaussian kernels to enhance blob-like features while suppressing background
   - Small Gaussian (σ_small) matches the PSF
   - Large Gaussian (σ_large) provides local background estimation
   - DoG = Small - Large highlights blob features
   - Pixels near the image edge are filtered with the in-bounds part of each Gaussian, on both filtering paths

2. **Variance Weighting (sCMOS)**: PSF-aware detection converts ADU per pixel to photons
   using `(adu - offset) * gain / qe` and uses variance `(readnoise / qe)^2` in photons².
   Direct parameters retain the image units and variance `(readnoise / gain)^2` in ADU².
   Calibration can be scalar or mapped. A pixel with a 0 or `NaN` in the gain or QE map is dead and left out. ROI pixels
   still come from the caller's ADU image. With either interface:
   - Low-noise pixels receive high weight (strong influence)
   - High-noise pixels receive low weight (reduced false positives)
   - The weights use the read noise only, not the shot noise of background and signal

3. **Local Maxima Detection**: Identifies peaks in the filtered image above the threshold

4. **Overlap Removal**: With `k = max(3, floor(Int, boxsize - overlap))`, detections are at
   least `cld(k, 2)` pixels apart along either axis. Of two equal maxima closer than that along
   both axes, the earlier detection is kept.

5. **ROI Extraction**: Supports odd and even sizes, with corners clamped to the image.
   One box per corner and frame is kept, from the brightest filtered detection.

The image's (rows, columns) must match the camera's pixel edges, otherwise `getboxes`
raises `DimensionMismatch`. Crop the camera together with the image.

## PSF-Aware Interface

The recommended interface automatically configures filter parameters from physical units:

```julia
(roi_batch, info) = getboxes(imagestack, camera;
    psf_sigma = 0.13,      # PSF width in microns (physical units)
    min_photons = 500.0)   # Detection threshold in photons
```

This automatically calculates:
- σ_small = 1.0 × psf_sigma (in pixels) - matches the PSF
- σ_large = 2.0 × psf_sigma (in pixels) - background suppression
- minval threshold from photons accounting for PSF spreading and DoG response

The threshold is the actual filter's peak response to a noise-free, pixel-integrated
Gaussian with `min_photons` photons centered on a pixel, with effective gain 1.
The sCMOS PSF-aware path detects in photons per pixel; direct `minval` keeps the
image's original units.
See [`BoxerConfig`](@ref) for subpixel-position effects. The sCMOS reference uses
uniform variance and its own Gaussian windows; its threshold can differ slightly
from the standard path. Noise and varying calibration affect real detections.

With an `SCMOSCamera`, `min_photons` counts photons before the quantum efficiency, while a
GaussMLE fit of the boxes reports photoelectrons, in a field also called `photons`. To put the
threshold at `N` photoelectrons, give `min_photons = N / qe`; with a QE map use its median, and
the threshold in photoelectrons then follows the local QE.

## Advanced Interface

Expert users can directly control filter parameters:

```julia
(roi_batch, info) = getboxes(imagestack, camera;
    sigma_small = 1.5,  # Small Gaussian sigma in pixels
    sigma_large = 3.0,  # Large Gaussian sigma in pixels
    minval = 10.0)      # DoG intensity threshold, in the image's units
```

Always give `minval`: its default of 0 keeps the local maxima of the noise too, hundreds of boxes per
128 × 128 frame of background alone. This interface also runs without a camera, but the boxes then carry
an `IdealCamera` with pixels of 1 μm, so positions are in pixels and a fit has no calibration.

## Documentation Structure

- [Examples](@ref) - Detailed usage examples with SMLMSim integration
- [API Reference](@ref) - Complete API documentation for all exported functions
