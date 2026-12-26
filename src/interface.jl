"""
    getboxes(imagestack, camera=nothing; kwargs...) -> (ROIBatch, BoxesInfo)

Detect particles/blobs in a multidimensional image stack and return
ROI batch with location tracking and processing metadata.

# Arguments
- `imagestack::AbstractArray{<:Real}`: A finite 2D image or 3D (rows, cols, frames) stack.
  Both image dimensions must be >= boxsize. Unsupported dimensions and undersized
  images raise `ArgumentError` before filtering. Zero frames returns an empty ROIBatch
  and BoxesInfo (CPU, zero batches). NaN/Inf raises `ArgumentError` with the count and
  first (row, col, frame), including under `:auto`; integer inputs skip the scan.
  Any array type works. A Float32 array that is read on demand is read one batch at a time;
  images on a GPU, and other element types, are first copied to a host Float32 array.
- `camera::Union{AbstractCamera,Nothing}`: Optional camera object (IdealCamera or SCMOSCamera) from SMLMData.
  If not provided, an IdealCamera of the image's size with 1 um pixels is created
  (coordinates in um equal pixels), so the result has no pixel size, offset, gain or read noise for
  a fit. `psf_sigma` needs a camera given here.
  The image's (rows, columns) must match the camera's pixel edges, otherwise raises
  `DimensionMismatch`. Crop the camera together with the image.

## Primary Interface (Recommended - PSF-Aware)
- `psf_sigma::Real`: PSF sigma in microns (physical units, e.g., 0.13 for 130nm PSF), the unit
  of the camera's pixel edges.
  Automatically converted to pixels using camera pixel size and sets the DoG filter parameters.
  Must be finite and > 0, and between 0.09 and 100 pixels: a value outside raises
  `ArgumentError`, as `psf_sigma` and the camera are most likely in different units. Below 0.3
  pixel a warning gives the width in pixels.
  **Requires a camera with uniform square pixels**
  (to within 5%; the x pixel size is used); otherwise use sigma_small/sigma_large in pixels.
- `min_photons::Union{Real,Nothing}`: Minimum total photons, finite and >= 0. Defaults to
  `nothing`; requires `psf_sigma`. With `psf_sigma`, omission uses 500.0.
  For sCMOS, each pixel is converted to photons before detection; the threshold
  uses effective gain 1. ROI data is still cut from the supplied ADU image.
  A noise-free, pixel-integrated Gaussian centered on a pixel just reaches the
  threshold at this photon count. See `BoxerConfig` for subpixel-position effects.
  With an `SCMOSCamera`, `min_photons` counts photons before the quantum efficiency, while a
  GaussMLE fit of the boxes reports photoelectrons, in a field also called `photons`. To put the
  threshold at `N` photoelectrons, give `min_photons = N / qe`; with a QE map use its median, and
  the threshold in photoelectrons then follows the local QE.

## Advanced Interface (Direct Control)
For expert users who want direct control over filter parameters:
Sigmas must be finite with `0 < sigma_small < sigma_large`; `minval` must be below Inf.

- `sigma_small::Real`: Small Gaussian sigma in pixels (default: 1.0).
- `sigma_large::Real`: Large Gaussian sigma in pixels (default: 2.0).
- `minval::Real`: DoG filter intensity threshold, in the image's units (default: 0.0, which keeps the
  local maxima of the noise too: hundreds of boxes per 128 × 128 frame of background alone).

Note: If `psf_sigma` is provided, it overrides sigma_small/sigma_large/minval, which are then not checked.

## Other Parameters
`boxsize >= 1`; `overlap` must be finite. Timeouts must be >= 0 (Inf allowed).
Invalid parameter values raise `ArgumentError` naming the field and value.

- `boxsize::Int`: ROI size in pixels, odd or even (default: 7).
- `overlap::Real`: pixels (default 2.0). Local maxima are found in a square window of k =
  max(3, ⌊boxsize − overlap⌋) pixels, so two detections in one frame are at least ⌈k/2⌉
  pixels apart along x or y. A larger `overlap` lets detections sit closer together. This is
  not a bound on box overlap: with the defaults, neighboring boxes can share 4 rows or
  columns.
- `backend::Symbol`: Compute backend - `:cpu`, `:gpu`, or `:auto` (default: `:auto`).
  - `:cpu` - Always use CPU
  - `:gpu` - Require GPU, wait for memory if needed (waits forever by default)
  - `:auto` - Try GPU with timeout, fall back to CPU on timeout or other GPU failures
- `auto_timeout::Real`: Max seconds to wait for GPU memory in `:auto` mode (default: 300.0).
- `gpu_timeout::Real`: Max seconds to wait for GPU memory in `:gpu` mode (default: Inf).
- `on_wait::Function`: Optional callback `(elapsed, available, required) -> nothing` for wait progress.

The GPU with the most free memory is used, whichever one the caller has active; the caller's
active GPU is the same after the call.
GPU memory queries use NVML when supported. Otherwise CUDA is queried on each device,
restoring the previous device and skipping NVML contention checks for that device.
Other device query errors warn and fall back to CPU in `:auto` mode, or propagate in `:gpu`.

GPU memory errors and an unavailable device are retried until `auto_timeout` under `:auto`,
then processing falls back to the CPU; any other GPU failure uses the CPU at once.
Under `:gpu`, resource errors are retried until `gpu_timeout`; any other error is raised
at once; an interrupt (Ctrl-C) always stops the call.
Resource retries halve the batch cap immediately; after a single-frame failure they
resume device polling. A frame larger than any GPU can free errors under `:gpu` or
uses the CPU immediately under `:auto`.

# Returns
Tuple of `(ROIBatch, BoxesInfo)`:

`ROIBatch` with the following fields:
- `data`: ROI stack (boxsize × boxsize × n_rois) containing image patches
- `x_corners`: Vector of each box's first column in the image (pixels, from 1)
- `y_corners`: Vector of each box's first row in the image (pixels, from 1)
- `frame_indices`: Vector of frame indices for each ROI: position in the stack given, from 1
- `camera`: Provided camera, or an IdealCamera of the image's size with 1 um pixels
  (coordinates in um equal pixels)
- `roi_size`: Size of each ROI (square)

`BoxesInfo` with the following fields:
- `backend`: Compute backend used (:gpu or :cpu)
- `elapsed_s`: Wall time in seconds
- `device_id`: GPU device ID (0-based), or -1 for CPU
- `n_rois`: Number of ROIs detected
- `batch_size`: Frames per batch during processing
- `n_batches`: Number of batches processed
- `memory_per_batch`: Estimated memory per batch in bytes

# Details on filtering

The image stack is convolved with a difference of Gaussians (DoG) filter
to identify blobs and local maxima. The DoG is computed from two Gaussian
kernels with standard deviations `sigma_small` and `sigma_large`.

When using the PSF-aware interface with `psf_sigma` (in microns):
- psf_sigma is converted to pixels using camera pixel size
- sigma_small = 1.0 × psf_sigma_pixels (matches the PSF)
- sigma_large = 2.0 × psf_sigma_pixels (background suppression)
- minval uses the actual filter kernels' peak response to a pixel-integrated Gaussian
  of min_photons photons, with effective gain 1. The sCMOS reference
  uses uniform variance and its own Gaussian windows, so thresholds can differ by path.

## Variance-Weighted Filtering (sCMOS)

When an SCMOSCamera is provided, the package uses **variance-weighted filtering** based on the
SMITE algorithm. A 0 or `NaN` in the gain or the QE map, or an offset or a read noise that is not finite,
marks a dead pixel: it gets no weight, whatever the image holds there, NaN and Inf included. Any other gain
or, in a map, QE that is not finite and positive counts as such a mark. Mark a pixel in the gain map if
GaussMLE is to leave it out of a fit too, as it does from version 0.5.0 on. Nothing is detected where dead
pixels leave less than a quarter of the narrow Gaussian's weight. The number of dead pixels is named once
per camera; a camera with nothing else raises `ArgumentError`. At every other pixel the read noise must be
positive, and with `psf_sigma` a QE given as one number must be finite and positive; otherwise
`ArgumentError` names the field and affected pixel count. A noise-free readout should use an IdealCamera
with the image in photons.
With an `SCMOSCamera`, the PSF-aware path (`psf_sigma`/`min_photons`) detects in
photons per pixel: `(adu - offset) * gain / qe`, with variance `(readnoise / qe)^2`
in photons². Offset, gain and QE may each be scalar or maps. The threshold uses effective gain 1 and the
variance-weighted reference response to `min_photons` photons (uniform variance).
Conversion runs on an owned batch copy on its device. ROI pixels are still cut
from the caller's ADU image and retain the supplied camera and coordinate convention.
The direct interface (`sigma_small`, `sigma_large`, `minval`) filters the image as
given with `(readnoise / gain)^2` in ADU²; `minval` stays in those image units.

Each pixel's contribution to the convolution is weighted by:

    weight = gaussian_kernel / variance

For PSF-aware detection, variance = (readnoise / qe)² in photons².
For direct parameters, variance = (readnoise / gain)² in ADU²
(gain in e⁻/ADU), including maps. This implements inverse variance weighting:
- Low-noise pixels receive high weight (strong influence on detection)
- High-noise pixels receive low weight (reduced influence, avoiding false positives)

The weights use the read noise only, not the shot noise of background and signal.

**Speed:** On the CPU the weighted sums are done as two one-dimensional passes per frame, with the
frames shared among Julia's threads; on the GPU in a KernelAbstractions.jl kernel. `backend` selects
between them, and they agree to Float32 rounding.

## Standard Filtering (IdealCamera or no camera)

Standard DoG convolution is used when no camera is provided or with IdealCamera.
The convolution runs as a KernelAbstractions kernel on the GPU, or via NNlib on the CPU,
depending on `backend`. At image edges, each Gaussian is normalized by its in-bounds
weights, as in the sCMOS path. Interior pixels retain the original convolution values.

After filtering, local maxima above `minval` are identified. Of two equal maxima
less than ⌈k/2⌉ pixels apart along both axes, the earlier detection is kept. The window covers k pixels per axis (see `overlap`); an
even k reaches one pixel farther right and down than left and up, so a mirrored image can give
slightly different boxes.
Boxes use `clamp(center - (boxsize - 1) ÷ 2, 1, image_size - boxsize + 1)` on each axis.
After clamping, only the brightest filtered detection per corner and frame is kept.

# Examples
```julia
# Recommended: PSF-aware detection with physical units
camera = IdealCamera(1:256, 1:256, 0.1f0)  # 256×256 pixels, 100nm pixel size

(roi_batch, info) = getboxes(imagestack, camera;
    psf_sigma = 0.13,              # PSF sigma in microns (physical units)
    min_photons = 500.0,           # Detect emitters with ≥500 photons
    boxsize = 11)

# Access results
boxes = roi_batch.data             # (11 × 11 × n_rois)
x_corners = roi_batch.x_corners    # x (col) positions
y_corners = roi_batch.y_corners    # y (row) positions
frames = roi_batch.frame_indices

# Check processing info
println("Backend: ", info.backend)
println("Elapsed: ", info.elapsed_s * 1000, " ms")

# Advanced: Direct control over filter parameters
(roi_batch, info) = getboxes(imagestack, camera;
    sigma_small = 1.5,  # Custom small Gaussian sigma
    sigma_large = 3.0,  # Custom large Gaussian sigma
    minval = 10.0)      # Custom intensity threshold

# Iterate over ROIs
for roi in roi_batch
    # roi is a SingleROI with .data, .corner, .frame_idx
    process(roi.data)
end
```
"""
function getboxes(imagestack::AbstractArray{<:Real}, camera::Union{AbstractCamera,Nothing}, config::BoxerConfig)
  ndims(imagestack) in (2, 3) || throw(ArgumentError(
      "imagestack has $(ndims(imagestack)) dimensions; expected a 2D image or 3D (rows, cols, frames) stack"))
  for dim in 1:2
    size(imagestack, dim) >= config.boxsize || throw(ArgumentError(
        "image dimension $dim has size $(size(imagestack, dim)), smaller than boxsize=$(config.boxsize)"))
  end
  if camera !== nothing
    image_size = (size(imagestack, 1), size(imagestack, 2))
    camera_size = (length(camera.pixel_edges_y) - 1, length(camera.pixel_edges_x) - 1)
    image_size == camera_size || throw(DimensionMismatch(
        "Image size $image_size does not match camera size $camera_size (rows, columns)"))
  end

  storage = gpu_storage(imagestack)
  storage === nothing || imagestack isa CuArray ||
    (imagestack = gather_gpu_view(imagestack, storage))
  # Box extraction needs a host copy anyway; keep caller-owned GPU storage untouched
  # and avoid allocating GPU conversion/reshape aliases outside batch cleanup.
  check_pixels = !(eltype(imagestack) <: Integer)
  dead = camera isa SCMOSCamera ? dead_pixels(camera) : nothing
  if imagestack isa CuArray
    source = imagestack
    imagestack = on_device(CUDA.deviceid(CUDA.device(source))) do  # it may not be the active GPU
      check_pixels && dead === nothing && validate_finite_pixels(source)
      Array(source)
    end
    # Float64 values can still overflow during the subsequent Float32 conversion, and what dead pixels
    # recorded is taken out batch by batch.
    check_pixels = check_pixels && (dead !== nothing || !(eltype(imagestack) <: Union{Float16,Float32}))
  end
  # Convert to Float32 for type stability throughout pipeline
  imagestack_f32 = imagestack isa AbstractArray{Float32} ? imagestack : Float32.(imagestack)
  # A finite wider value can overflow in that conversion; name that cause, not "non-finite".
  check_pixels && !(eltype(imagestack) <: Union{Float16,Float32}) &&
    !pixels_are_finite(imagestack_f32) && validate_float32_range(imagestack, dead)

  # Create args from config
  args = GetBoxesArgs(;
      imagestack=imagestack_f32,
      camera=camera,
      boxsize=config.boxsize,
      overlap=config.overlap,
      psf_sigma=config.psf_sigma,
      min_photons=config.min_photons,
      sigma_small=config.psf_sigma === nothing ? config.sigma_small : nothing,
      sigma_large=config.psf_sigma === nothing ? config.sigma_large : nothing,
      minval=config.psf_sigma === nothing ? config.minval : nothing,
      backend=config.backend,
      auto_timeout=config.auto_timeout,
      gpu_timeout=config.gpu_timeout,
      on_wait=config.on_wait,
      check_pixels
  )
  return _getboxes_impl(args)
end

"""
    reads_in_place(image) -> Bool

Whether the filters can read a host image where it is: an `Array`, or Base's wrappers of one
with plain indices. A KernelAbstractions kernel may not accept any other array type (such as a
lazily read file), so the CPU path copies those to an `Array`, one batch at a time.
"""
reads_in_place(::Array) = true
reads_in_place(image::Union{PermutedDimsArray,Base.ReshapedArray,Base.ReinterpretArray}) =
  reads_in_place(parent(image))
reads_in_place(image::SubArray) = reads_in_place(parent(image)) &&
  all(i -> i isa Union{Integer,Array,Base.Slice,UnitRange,StepRange,Base.OneTo}, parentindices(image))
reads_in_place(::AbstractArray) = false

"""The `CuArray` that holds `image`'s pixels, itself or under its wrappers, or `nothing`."""
gpu_storage(image::CuArray) = image
function gpu_storage(image::AbstractArray)
  inner = parent(image)
  return inner === image || !(inner isa AbstractArray) ? nothing : gpu_storage(inner)
end

"""
    gather_gpu_view(image, storage) -> Array

Copy `image`, a cropped or permuted view of the `CuArray` `storage`, to a host `Array` on that
array's own GPU, in parts of at most 64 MiB (or one frame), and return the memory it used there.
"""
function gather_gpu_view(image, storage::CuArray)
  image = reshape(image, size(image))
  host = Array{eltype(image)}(undef, size(image))
  isempty(host) && return host
  frame_pixels = size(image, 1) * size(image, 2)
  nframes = size(image, 3)
  part_frames = clamp(64 * 2^20 ÷ (frame_pixels * sizeof(eltype(image))), 1, nframes)
  on_device(CUDA.deviceid(CUDA.device(storage))) do
    for start in 1:part_frames:nframes
      part = ndims(image) == 2 ? image :
        view(image, :, :, start:min(start + part_frames - 1, nframes))
      dense = nothing
      completed = false
      try
        dense = CuArray{eltype(image)}(undef, size(part))
        dense .= part
        copyto!(host, (start - 1) * frame_pixels + 1, dense, 1, length(dense))
        completed = true
      finally
        free_gpu_arrays(dense; failed=!completed)
        completed || reclaim_failed_gpu_attempt()
      end
    end
    release_gpu_memory()
  end
  return host
end

# Kwargs calling convention (forwards to Config form)
function getboxes(imagestack::AbstractArray{<:Real}, camera::Union{AbstractCamera,Nothing}=nothing;
                  psf_sigma::Union{Real,Nothing}=nothing,
                  min_photons::Union{Real,Nothing}=nothing,
                  sigma_small::Union{Real,Nothing}=nothing,
                  sigma_large::Union{Real,Nothing}=nothing,
                  minval::Union{Real,Nothing}=nothing,
                  boxsize::Int=7,
                  overlap::Real=2.0,
                  backend::Symbol=:auto,
                  auto_timeout::Real=300.0,
                  gpu_timeout::Real=Inf,
                  on_wait=nothing)
  # Build config from kwargs
  config = BoxerConfig(
      psf_sigma=psf_sigma === nothing ? nothing : Float64(psf_sigma),
      min_photons=min_photons === nothing ? nothing : Float64(min_photons),
      sigma_small=Float64(sigma_small === nothing ? 1.0 : sigma_small),
      sigma_large=Float64(sigma_large === nothing ? 2.0 : sigma_large),
      minval=Float64(minval === nothing ? 0.0 : minval),
      boxsize=boxsize,
      overlap=Float64(overlap),
      backend=backend,
      auto_timeout=Float64(auto_timeout),
      gpu_timeout=Float64(gpu_timeout),
      on_wait=on_wait
  )

  return getboxes(imagestack, camera, config)
end

"""Scan host pixels without a mask; CuArray dispatch uses an explicitly freed device flag."""
pixels_are_finite(image) = mapreduce(isfinite, &, image; init=true)

"""
    clear_dead_pixels!(batch, dead)

Set the pixels that the camera marks as dead to 0 in every frame of an owned `batch`, on its device.
They have no weight, whatever they recorded, but NaN and Inf times 0 are NaN.
"""
function clear_dead_pixels!(batch, dead)
  mask = nothing
  completed = false
  try
    mask = batch isa CuArray ? CuArray(dead) : dead
    batch .= ifelse.(mask, zero(eltype(batch)), batch)
    completed = true
  finally
    free_gpu_arrays(mask; failed=!completed)
  end
  return batch
end

"""
The number of values in `image` for which `isbad` holds, dead pixels aside, and the first
(row, column, frame) in storage order, or `nothing`.
"""
function find_bad_pixels(isbad, image, dead)
  counts(index) = isbad(image[index]) && (dead === nothing || !dead[index[1], index[2]])
  indices = CartesianIndices(image)
  first_index = findfirst(counts, indices)
  first_index === nothing && return 0, nothing
  return count(counts, indices), (first_index[1], first_index[2], ndims(image) == 2 ? 1 : first_index[ndims(image)])
end

"""Report all non-finite pixels that are not `dead`, and the first (row, column, frame), in storage order."""
function validate_finite_pixels(image, dead=nothing)
  eltype(image) <: Integer && return nothing
  pixels_are_finite(image) && return nothing
  # Diagnostics are only needed on error. A host copy avoids GC-managed count and
  # findfirst reduction buffers when the caller supplied a CuArray directly.
  affected, place = find_bad_pixels(!isfinite, image isa CuArray ? Array(image) : image, dead)
  affected == 0 || throw(ArgumentError("imagestack has $affected non-finite pixels; first (row, col, frame) = $place"))
  return nothing
end

"""Report finite pixels, not `dead`, that are outside Float32's range, which detection converts to."""
function validate_float32_range(image, dead)
  affected, place = find_bad_pixels(x -> isfinite(x) && !isfinite(Float32(x)), image, dead)
  affected == 0 || throw(ArgumentError("imagestack has $affected finite pixels outside Float32's range " *
    "(magnitude above $(floatmax(Float32))), which detection converts to; first (row, col, frame) = $place"))
  return nothing
end

"""
    frames_per_batch(nframes, memory_per_frame, max_free_mem, max_batch_frames) -> Int

Choose a batch size from available memory and the frame cap retained across GPU retries.
Always attempt at least one frame.
"""
function frames_per_batch(nframes, memory_per_frame, max_free_mem, max_batch_frames)
  memory_cap = max(1, floor(Int, max_free_mem / memory_per_frame))
  return min(nframes, memory_cap, max_batch_frames)
end

"""
    gpu_batch_cap(nframes, frame_pixels) -> Int

Most frames in one GPU batch, whatever the free memory: the batch must have fewer than 2^31
pixels. CUDA.jl before 6.5 numbers them with an Int32 in `findall`, which finds the detections,
so later pixels were missed and memory outside the batch was read. It numbers whole blocks of up
to 1024 threads, the last one past the batch's end. A GPU with more than about 52 GB free can
hold such a batch. One frame is always tried, even one of more pixels.
"""
gpu_batch_cap(nframes, frame_pixels) =
  min(nframes, max(1, (typemax(Int32) - 1024) ÷ frame_pixels))

"""
    _process_with_batching(imagestack, args, kernelsize, max_free_mem; use_gpu,
                           max_batch_frames=size(imagestack, 4), batch_cleanup=nothing)

Process imagestack with memory-aware batching. Handles both single-batch (fits in memory)
and multi-batch (too large) cases.

Returns `(coords, batch_size, n_batches, memory_per_batch)`. If an input pixel that is not dead is
non-finite, `coords` is the marker `nothing`: all owned temporaries are freed normally,
and the caller reports the input error after releasing device memory.

# Arguments
- `imagestack`: 4D image stack (ny, nx, 1, nframes)
- `args`: GetBoxesArgs with filter parameters
- `kernelsize`: Kernel size for local max detection
- `max_free_mem`: Available memory in bytes
- `use_gpu`: Whether to use GPU for processing
- `max_batch_frames`: Optional cap on frames per batch, retained across GPU retries
- `batch_cleanup`: Optional function called after each batch (e.g., for GC)
"""
function _process_with_batching(imagestack, args, kernelsize, max_free_mem;
    use_gpu::Bool, max_batch_frames::Int=size(imagestack, 4),
    batch_cleanup::Union{Function,Nothing}=nothing)
  n_images = size(imagestack, 4)
  n_images == 0 && return Matrix{Float64}[], 0, 0, 0
  memory_per_frame = estimate_gpu_memory_per_frame(
    size(imagestack, 1), size(imagestack, 2), args.camera;
    detect_in_photons=args.detect_in_photons)
  batch_size = frames_per_batch(n_images, memory_per_frame, max_free_mem, max_batch_frames)
  n_batches = cld(n_images, batch_size)
  memory_per_batch = batch_size * memory_per_frame
  # Whether each batch is a copy made here, not the caller's own storage.
  owned = use_gpu || n_batches != 1 || !reads_in_place(imagestack)

  coords = Vector{Matrix{Float64}}(undef, 0)
  for i in 1:n_batches
    start_idx = (i - 1) * batch_size + 1
    end_idx = min(i * batch_size, n_images)
    batch = filtered_batch = nothing
    local coords_batch
    batch_owned = owned
    completed = false
    try
      # Upload once, then check the same storage the GPU filter will read. Return
      # invalid input normally so its ArgumentError never crosses the GPU catch.
      if use_gpu
        source = n_batches == 1 ? imagestack : @view(imagestack[:, :, :, start_idx:end_idx])
        batch = source isa CuArray ? copy(source) : CuArray(source)
      else
        batch = !owned ? imagestack :
          n_batches == 1 ? Array(imagestack) : imagestack[:, :, :, start_idx:end_idx]
      end
      if args.check_pixels && !pixels_are_finite(batch)
        if args.dead !== nothing
          batch_owned || (batch = copy(batch))
          batch_owned = true
          clear_dead_pixels!(batch, args.dead)
        end
        if args.dead === nothing || !pixels_are_finite(batch)
          completed = true
          return nothing, batch_size, n_batches, memory_per_batch
        end
      end
      filtered_batch = dog_filter(batch, args; use_gpu,
          owned_input=batch_owned)
      coords_batch = findlocalmax(filtered_batch, kernelsize; minval=args.minval, use_gpu)
      completed = true
    finally
      free_gpu_arrays(filtered_batch, batch_owned ? batch : nothing;
        failed=!completed)
    end

    if n_batches == 1
      coords = coords_batch
    else
      # Offset frame indices to actual frame numbers.
      frame_offset = start_idx - 1
      for coord_matrix in coords_batch
        coord_matrix[:, 3] .+= frame_offset
      end
      append!(coords, coords_batch)
    end
    if n_batches > 1 && batch_cleanup !== nothing
      filtered_batch = nothing
      batch = nothing
      batch_cleanup()
    end
  end
  return coords, batch_size, n_batches, memory_per_batch
end

"""
    process_on_gpu(imagestack, args, kernelsize, dev_id, memory_per_frame, batch_cap, attempt_frames)

One GPU attempt on device `dev_id`: process the stack, then release its GPU memory, on success
and on failure alike. The caller's active device is unchanged afterwards. `attempt_frames[]`
is set to the frames per batch tried, for the retry after a failure. Returns the
`_process_with_batching` result.
"""
function process_on_gpu(imagestack, args, kernelsize, dev_id, memory_per_frame, batch_cap,
    attempt_frames::Ref{Int})
  return on_device(dev_id) do
    try
      max_free_mem = CUDA.free_memory()
      attempt_frames[] = frames_per_batch(size(imagestack, 4), memory_per_frame,
        max_free_mem, batch_cap)
      result = _process_with_batching(imagestack, args, kernelsize, max_free_mem;
        use_gpu=true, max_batch_frames=batch_cap)
      release_gpu_memory()
      result
    catch
      # On this device, before the caller's is active again.
      reclaim_failed_gpu_attempt()
      rethrow()
    end
  end
end

"""
    _getboxes_impl(args::GetBoxesArgs)

Internal implementation of getboxes that does the actual work.
"""
function _getboxes_impl(args::GetBoxesArgs)
  start_ns = time_ns()

  imagestack = reshape_for_flux(args.imagestack)

  minkernelsize = 3
  kernelsize = floor(Int, max(minkernelsize, args.boxsize - args.overlap))

  # Estimate memory needed for at least 1 frame (minimum batch)
  nrows, ncols = size(imagestack, 1), size(imagestack, 2)
  min_memory_needed = estimate_gpu_memory_per_frame(nrows, ncols, args.camera;
      detect_in_photons=args.detect_in_photons)

  # Track results
  actual_backend = :cpu
  device_id = -1
  batch_size = 0
  n_batches = 0
  memory_per_batch = 0
  gpu_succeeded = false

  empty_stack = size(imagestack, 4) == 0
  coords = Matrix{Float64}[]
  if !empty_stack && args.backend != :cpu && has_cuda()
    timeout = args.backend == :auto ? args.auto_timeout : args.gpu_timeout
    deadline = time() + timeout
    gpu_fallback = false
    batch_cap = gpu_batch_cap(size(imagestack, 4), nrows * ncols)
    failed_batch_size = 1
    poll_device = true
    dev_id = -1

    totals = try
      map(CUDA.totalmem, CUDA.devices())
    catch e
      (args.backend == :gpu || !is_gpu_query_error(e)) && rethrow()
      @warn "GPU device query failed, using CPU" exception=(e, catch_backtrace())
      gpu_fallback = true
      Int[]
    end
    frame_need = ceil(Int, 1.5 * min_memory_needed)
    if !gpu_fallback && !frame_fits_some_gpu(frame_need, totals, GPU_CONTEXT_RESERVE)
      largest = isempty(totals) ? 0 : maximum(totals)
      largest_free = largest >= GPU_CONTEXT_RESERVE ? largest - GPU_CONTEXT_RESERVE : 0
      message = "No visible GPU can free enough memory for one frame: need " *
        "$(Base.format_bytes(frame_need)) including the safety margin; " *
        "largest device can free $(Base.format_bytes(largest_free)) " *
        "(after a $(Base.format_bytes(GPU_CONTEXT_RESERVE)) context/driver reserve)"
      args.backend == :gpu && error(message)
      @warn "$message; using the CPU"
      gpu_fallback = true
    end

    while !gpu_succeeded && !gpu_fallback && time() < deadline
      if poll_device
        remaining = max(0.0, deadline - time())
        available, dev_id = try
          poll_gpu_nvml(min_memory_needed; timeout=remaining, on_wait=args.on_wait)
        catch e
          (args.backend == :gpu || !is_gpu_query_error(e)) && rethrow()
          @warn "GPU device query failed, using CPU" exception=(e, catch_backtrace())
          gpu_fallback = true
          break
        end
        !available && break
      end

      attempt_frames = Ref(1)  # read after a failure
      try
        coords, batch_size, n_batches, memory_per_batch = process_on_gpu(
          imagestack, args, kernelsize, dev_id, min_memory_needed, batch_cap, attempt_frames)
        device_id = dev_id
        actual_backend = :gpu
        gpu_succeeded = true
      catch e
        attempt_batch_size = attempt_frames[]
        e isa InterruptException && rethrow()
        if !is_gpu_resource_error(e)
          args.backend == :gpu && rethrow()
          @warn "GPU processing failed; using the CPU" exception=(e, catch_backtrace())
          gpu_fallback = true
          break
        end
        failed_batch_size = attempt_batch_size
        @warn "GPU failed, releasing memory and retrying" exception=e
        if attempt_batch_size > 1
          batch_cap = max(1, attempt_batch_size ÷ 2)
          poll_device = false
        else
          poll_device = true
        end
      end
    end

    if !gpu_succeeded
      if args.backend == :gpu
        failed_memory = failed_batch_size * min_memory_needed
        error("GPU processing failed after $(timeout)s. " *
          "Failed batch: $failed_batch_size frame(s), " *
          "requiring $(Base.format_bytes(failed_memory))")
      elseif !gpu_fallback
        @warn "GPU unavailable after $(timeout)s, using CPU"
      end
    end
  elseif !empty_stack && args.backend == :gpu
      args.check_pixels && validate_finite_pixels(args.imagestack, args.dead)
      error("GPU backend requested but CUDA is not functional")
  end

  if !empty_stack && !gpu_succeeded
      # CPU path
      max_free_mem = Sys.free_memory()
      coords, batch_size, n_batches, memory_per_batch = _process_with_batching(
          imagestack, args, kernelsize, max_free_mem;
          use_gpu=false,
          batch_cleanup=() -> GC.gc(false))
  end

  # A pixel-check marker takes the normal cleanup path above. Reporting it here
  # cannot be confused with a GPU fault or trigger the :auto CPU fallback.
  coords === nothing && validate_finite_pixels(args.imagestack, args.dead)

  maxcoords = empty_stack ? zeros(0, 4) : removeoverlap(coords, args)

  boxstack, boxcoords = getboxstack(imagestack, maxcoords, args)

  # Create ROIBatch
  # Convert boxcoords (row, col, frame) to separate x_corners, y_corners vectors
  n_rois = size(boxstack, 3)
  x_corners = Vector{Int32}(undef, n_rois)
  y_corners = Vector{Int32}(undef, n_rois)
  frame_indices = Vector{Int32}(undef, n_rois)

  for i in 1:n_rois
    x_corners[i] = Int32(boxcoords[i, 2])  # x = col
    y_corners[i] = Int32(boxcoords[i, 1])  # y = row
    frame_indices[i] = Int32(boxcoords[i, 3])
  end

  # Use provided camera or create an image-sized IdealCamera with 1 um pixels
  camera = if args.camera !== nothing
    args.camera
  else
    # The three-argument constructor takes pixel centers
    img_rows, img_cols = size(imagestack, 1), size(imagestack, 2)
    IdealCamera(
      1:img_cols,  # pixel centers x
      1:img_rows,  # pixel centers y
      1.0f0        # pixel size (um)
    )
  end

  roi_batch = ROIBatch(boxstack, x_corners, y_corners, frame_indices, camera)
  elapsed_s = (time_ns() - start_ns) / 1e9
  info = BoxesInfo(actual_backend, elapsed_s, device_id, n_rois, batch_size, n_batches, memory_per_batch)

  return (roi_batch, info)
end
