# Examples

This page demonstrates common usage patterns for SMLMBoxer.jl with complete working examples.

## Basic Detection Pipeline

This example shows the complete workflow from synthetic data generation to detection and validation.

### Setup and Synthetic Data

```julia
using SMLMBoxer, SMLMData, SMLMSim
using MicroscopePSFs

# Create camera
pixel_size = 0.1f0  # μm/pixel (Float32)
camera = IdealCamera(1:256, 1:256, pixel_size)

# Create synthetic emitters
emitters = Emitter2DFit{Float64}[]
for i in 1:10, j in 1:10
    x = (i + 0.5) * 2.0  # 2 μm spacing
    y = (j + 0.5) * 2.0
    photons = 1000.0
    bg = 10.0
    push!(emitters, Emitter2DFit{Float64}(
        x, y, photons, bg,
        0.0, 0.0, 0.0, 0.0;  # uncertainties
        frame = 1, id = length(emitters)+1
    ))
end

# Generate synthetic images
smld = BasicSMLD(emitters, camera, 1, 1)
psf = GaussianPSF(0.13)  # 130 nm sigma
imagestack, _ = gen_images(smld, psf; poisson_noise=true, bg=10.0)
```

### Detection with PSF-Aware Interface

```julia
# Detect using recommended PSF-aware interface
(roi_batch, info) = getboxes(Float32.(imagestack), camera;
    psf_sigma = 0.13,      # PSF sigma in microns
    min_photons = 500.0,   # Detection threshold
    boxsize = 11,          # ROI size
    backend = :cpu)        # Use :auto for GPU acceleration

# Check results by position. The number of boxes alone hides errors: 90 emitters found and 10 false
# boxes also make 100 boxes. The emitters here are 2 μm apart, so a box belongs to one at most.
function match_boxes(roi_batch, emitters, pixel_size; radius=0.2)
    half_box = (roi_batch.roi_size - 1) ÷ 2
    x = (roi_batch.x_corners .+ half_box .- 0.5) .* pixel_size
    y = (roi_batch.y_corners .+ half_box .- 0.5) .* pixel_size
    found = count(e -> any(hypot.(x .- e.x, y .- e.y) .< radius), emitters)
    false_boxes = count(k -> !any(e -> hypot(x[k] - e.x, y[k] - e.y) < radius, emitters), eachindex(x))
    return found, false_boxes
end

(found, false_boxes) = match_boxes(roi_batch, emitters, pixel_size)
println("Found $found of $(length(emitters)) emitters, $false_boxes boxes without one")
```

### Accessing Detection Results

```julia
# ROIBatch provides multiple access patterns

# 1. Direct field access
boxes = roi_batch.data              # (boxsize × boxsize × n_rois)
x_positions = roi_batch.x_corners   # x (column) corners
y_positions = roi_batch.y_corners   # y (row) corners
frames = roi_batch.frame_indices    # frame numbers

# 2. Iteration over SingleROI objects
for (i, roi) in enumerate(roi_batch)
    println("ROI $i:")
    println("  Corner: ($(roi.corner[1]), $(roi.corner[2]))")
    println("  Frame: $(roi.frame_idx)")
    println("  Data size: $(size(roi.data))")
    println("  Total intensity: $(sum(roi.data))")
end

# 3. Array-like indexing
first_roi = roi_batch[1]  # Returns SingleROI
println("First detection at ($(first_roi.corner[1]), $(first_roi.corner[2]))")
```

## sCMOS Camera with Variance Weighting

This example demonstrates variance-weighted detection for sCMOS cameras with spatially-varying noise.

With an `SCMOSCamera`, the PSF-aware path (`psf_sigma`/`min_photons`) detects in photons per
pixel, `(adu - offset) * gain / qe`, weighting each pixel by `1 / (readnoise / qe)^2`; boxes are
still cut from the ADU image. The direct interface (`sigma_small`, `sigma_large`, `minval`)
filters the image as given, weighted by `1 / (readnoise / gain)^2` in ADU².

With an `SCMOSCamera`, `min_photons` counts photons before the quantum efficiency, while a
GaussMLE fit of the boxes reports photoelectrons, in a field also called `photons`. To put the
threshold at `N` photoelectrons, give `min_photons = N / qe`; with a QE map use its median, and
the threshold in photoelectrons then follows the local QE. In this example, with a QE of 0.9,
500 photons are 450 photoelectrons.

The image dimensions must match the camera's pixel edges.

### Creating sCMOS Camera

```julia
using SMLMBoxer, SMLMData, SMLMSim

# Create readnoise map with spatial gradient
n_pixels = 256
readnoise_map = zeros(Float32, n_pixels, n_pixels)
for i in 1:n_pixels, j in 1:n_pixels
    # Low noise (2 e⁻) on left, high noise (20 e⁻) on right
    gradient = (j - 1) / (n_pixels - 1)
    readnoise_map[i, j] = 2.0 + 18.0 * gradient
end

# Create sCMOS camera (use Float32 literals to match readnoise_map type)
camera = SCMOSCamera(
    n_pixels, n_pixels,     # dimensions
    0.1f0,                  # pixel size (μm)
    readnoise_map,          # per-pixel readnoise (e⁻)
    offset = 100.0f0,       # ADU
    gain = 2.0f0,           # e⁻/ADU
    qe = 0.9f0              # quantum efficiency
)
```

### Detection with Automatic Variance Weighting

```julia
# Generate sCMOS image (see basic example for emitter creation)
smld_scmos = BasicSMLD(emitters, camera, 1, 1)
imagestack, _ = gen_images(smld_scmos, psf; camera_noise=true, bg=10.0)

# Detection automatically uses variance weighting for SCMOSCamera
(roi_batch, info) = getboxes(Float32.(imagestack), camera;
    psf_sigma = 0.13,
    min_photons = 500.0,
    boxsize = 11,
    backend = :auto)  # GPU with CPU fallback

# Emitters found in the low-noise and the high-noise half (`match_boxes` is in the basic example)
middle = n_pixels / 2 * pixel_size
low, high = filter(e -> e.x < middle, emitters), filter(e -> e.x >= middle, emitters)
println("Low-noise half: found $(match_boxes(roi_batch, low, pixel_size)[1]) of $(length(low)) emitters")
println("High-noise half: found $(match_boxes(roi_batch, high, pixel_size)[1]) of $(length(high)) emitters")
println("Boxes without an emitter: $(match_boxes(roi_batch, emitters, pixel_size)[2])")
```

## Advanced Interface: Direct Parameter Control

For expert users who want precise control over filter parameters.

### Custom DoG Parameters

Pass the camera here too. Without one, the boxes carry an `IdealCamera` with pixels of 1 μm:
positions come out in pixels, and a fit that reads the camera from the boxes has no offset, gain or
read noise.

```julia
# Direct control over DoG filter sigmas and threshold
(roi_batch, info) = getboxes(imagestack, camera;
    sigma_small = 1.5,  # Small Gaussian sigma (pixels)
    sigma_large = 3.0,  # Large Gaussian sigma (pixels)
    minval = 5.0,       # DoG threshold, in the image's units (ADU here)
    boxsize = 9,
    overlap = 2.0)

# This bypasses PSF-aware automatic configuration
# Useful for non-standard PSFs or custom detection criteria
```

### Parameter Tuning Workflow

```julia
# Compare filter widths on simulated data, where the true positions (`emitters`) are known, with
# `match_boxes` from the first example. The number of boxes alone is no guide: at one `minval`, a
# narrower filter gives more boxes, of noise as well.
for sigma in [1.0, 1.3, 1.5, 2.0]
    (tuned, _) = getboxes(imagestack, camera;
        sigma_small = sigma,
        sigma_large = 2.0 * sigma,
        minval = 5.0,
        backend = :cpu)

    n_found, n_false = match_boxes(tuned, emitters, pixel_size)
    println("sigma $sigma: found $n_found of $(length(emitters)) emitters, $n_false boxes without one")
end
```

## GPU Acceleration

Use GPU acceleration for processing large datasets. See [GPU Support](@ref) on Home
for supported hardware.

To use `using CUDA` in your own code, run `Pkg.add("CUDA")` in your environment;
SMLMBoxer's dependency does not expose it there. `getboxes` itself does not need it.

### Basic GPU Usage

```julia
using CUDA

# Check GPU availability
if CUDA.functional()
    println("GPU detected: $(CUDA.name(CUDA.device()))")
    println("Available memory: $(CUDA.free_memory() / 1024^3) GB")
else
    println("No GPU available, using CPU")
end

# GPU acceleration enabled by default
(roi_batch_gpu, info_gpu) = getboxes(imagestack, camera;
    psf_sigma = 0.13,
    min_photons = 500.0,
    backend = :auto)  # Try GPU, fall back to CPU

# Benchmark GPU vs CPU
@time (roi_batch_cpu, _) = getboxes(imagestack, camera;
    psf_sigma = 0.13, min_photons = 500.0, backend = :cpu)

@time (roi_batch_gpu, _) = getboxes(imagestack, camera;
    psf_sigma = 0.13, min_photons = 500.0, backend = :auto)
```

### Short stacks

After warmup, a 256×256×10 GPU call takes about 0.75 ms on the RTX 4090 in 0.4.0,
down from about 57 ms in 0.3.4 (medians of 0.73–0.84 ms across CUDA.jl 6.4.2 and
6.5.0). In 0.4.0 the GPU won from one frame at every size tested (128, 256 and 512 px), with
either camera path and either one or 32 CPU threads on the AMD Ryzen 9 5950X.

GPU arrays are freed as soon as each batch is done, and the release after a successful
call no longer runs a full garbage collection. Release after a short call takes
about 0.02 ms on the RTX 4090; returning 2 GiB to the driver takes
about 42 ms.

### Large Dataset Processing

```julia
# SMLMBoxer automatically batches large datasets that exceed GPU memory
large_stack = zeros(Float32, 256, 256, 1000)  # 1000 frames, same size as the camera

# Automatic batching handles memory constraints
(roi_large, info_large) = getboxes(large_stack, camera;
    psf_sigma = 0.13,
    min_photons = 500.0,
    backend = :auto)  # Batches frames to fit GPU memory

println("Processed $(size(large_stack, 3)) frames")
println("Total detections: $(length(roi_large))")
```

## Integration with Downstream Analysis

### Preparing ROIs for Fitting

```julia
# ROIBatch integrates directly with SMLMData fitting pipelines

# Example: Filter ROIs by intensity before fitting. The boxes hold the image as given (ADU here), so
# every pixel also has the camera's offset and the background: take off the mean of the box's
# outermost pixels first
using Statistics
min_intensity = 200.0  # ADU
n = roi_batch.roi_size
border = [r in (1, n) || c in (1, n) for r in 1:n, c in 1:n]
intensity(roi) = sum(roi.data .- mean(roi.data[border]))
keep = [i for i in 1:length(roi_batch) if intensity(roi_batch[i]) > min_intensity]

println("Kept $(length(keep))/$(length(roi_batch)) ROIs")

# ROIs maintain coordinate information for fitting
for roi in (roi_batch[i] for i in keep)
    # Each roi contains:
    # - roi.data: Image patch
    # - roi.corner: First column and row of the box in the image (pixels, from 1)
    # - roi.frame_idx: Frame number
    # Ready for localization fitting (e.g., GaussMLE.jl)
end
```

### Extracting ROI Centers

A box at the image border is shifted inward, so its center pixel is not the detected maximum.

```julia
# Corners are pixel numbers in the image, from 1. The detected pixel of a box away from the border:
center_offset = (roi_batch.roi_size - 1) ÷ 2

x_centers = roi_batch.x_corners .+ center_offset
y_centers = roi_batch.y_corners .+ center_offset

# Convert to physical coordinates (µm) with the camera's own pixel centers, which also holds for a
# cropped camera, whose first edge is not 0 (MicroscopePSFs exports the same name)
pixel_centers_x, pixel_centers_y = SMLMData.get_pixel_centers(camera)
x_microns = pixel_centers_x[x_centers]
y_microns = pixel_centers_y[y_centers]

println("First detection center: ($(x_microns[1]), $(y_microns[1])) μm")
```

## Common Patterns

### Multi-Frame Time Series

```julia
# Detect particles in each frame of time series
n_frames = size(imagestack, 3)

# getboxes processes entire stack and tracks frame indices: positions in the stack given, from 1
(roi_batch, info) = getboxes(imagestack, camera;
    psf_sigma = 0.13,
    min_photons = 500.0,
    boxsize = 11)

# Count detections in every frame, those without any included (they count in an average)
detections_per_frame = [count(==(f), roi_batch.frame_indices) for f in 1:n_frames]

println("Frame-by-frame detection counts:")
for (frame, n) in enumerate(detections_per_frame)
    println("  Frame $frame: $n detections")
end
println("Average: $(length(roi_batch) / n_frames) detections per frame")
```

### Quality Filtering

```julia
# Filter detections by quality metrics
using Statistics
function filter_by_quality(roi_batch; min_snr=3.0)
    keep_indices = Int[]
    n = roi_batch.roi_size
    border = [r in (1, n) || c in (1, n) for r in 1:n, c in 1:n]

    for i in 1:length(roi_batch)
        data = roi_batch[i].data

        # Simple peak SNR: background and noise from the box's outermost pixels. The box must be
        # wide enough (11 pixels for a PSF sigma of 1.3) that the spot does not reach them
        bg_estimate = median(data[border])
        noise_estimate = std(data[border])
        snr = (maximum(data) - bg_estimate) / noise_estimate

        if snr >= min_snr
            push!(keep_indices, i)
        end
    end

    return ROIBatch(roi_batch.data[:, :, keep_indices],
                    roi_batch.x_corners[keep_indices],
                    roi_batch.y_corners[keep_indices],
                    roi_batch.frame_indices[keep_indices],
                    roi_batch.camera)
end

# Apply filtering
high_quality_rois = filter_by_quality(roi_batch, min_snr=5.0)
println("Kept $(length(high_quality_rois))/$(length(roi_batch)) high-quality ROIs")
```

### Batch Processing Multiple Files

```julia
# Process multiple SMLM acquisitions
file_paths = ["dataset1.tif", "dataset2.tif", "dataset3.tif"]

all_detections = []
for (i, path) in enumerate(file_paths)
    # Load image stack (implementation depends on file format)
    imagestack = load_image_stack(path)

    # Detect
    (roi_batch, info) = getboxes(imagestack, camera;
        psf_sigma = 0.13,
        min_photons = 500.0)

    println("File $i: $(length(roi_batch)) detections")
    push!(all_detections, roi_batch)
end

# Combine results for aggregate analysis
total_detections = sum(length, all_detections)
println("Total detections across all files: $total_detections")
```
