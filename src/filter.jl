"""
   reshape_for_flux(arr::AbstractArray)

Reshape array to have singleton dims for NNlib convolution.  

# Arguments
- `arr`: Input array, must be 2D or 3D

# Returns
- Reshaped array with added singleton dimensions
"""
function reshape_for_flux(arr::AbstractArray{<:Real})
    dims = ndims(arr)
    if dims == 2
        # If the array is 2D, we'll add two singleton dimensions at the end
        return reshape(arr, size(arr)..., 1, 1)
    elseif dims == 3
        # If the array is 3D, we'll add a singleton dimension in the third position
        s = size(arr)
        return reshape(arr, s[1], s[2], 1, s[3])
    else
        error("Input array must be 2D or 3D")
    end
end

"""
   gaussian_2d(sigma, ksize)
 
Create a 2D Gaussian kernel.

# Arguments  
- `sigma`: Standard deviation
- `kernelsize`: Kernel size

# Returns
- `kernel`: Normalized 2D Gaussian kernel  
""" 
function gaussian_2d(sigma::Float32, kernelsize::Int)
    kernel = zeros(Float32, kernelsize, kernelsize)
    center = kernelsize % 2 == 0 ? kernelsize ÷ 2 + 0.5 : (kernelsize + 1) ÷ 2

    for i in 1:kernelsize
        for j in 1:kernelsize
            x = i - center
            y = j - center
            kernel[i, j] = exp(-(x^2 + y^2) / (2 * sigma^2))
        end
    end
    return kernel ./ sum(kernel)
end

"""   
dog_kernel(s1, s2)

Compute difference of Gaussian kernels.   
 
# Arguments
- `sigma_small`: Sigma for small Gaussian 
- `sigma_large`: Sigma for large Gaussian

# Returns
- `dog`: Difference of Gaussians kernel
"""
function dog_kernel(sigma_small::Float32, sigma_large::Float32)
    kernel_small, kernel_large = dog_kernel_pair(sigma_small, sigma_large)
    return kernel_small .- kernel_large
end

"""
    round_up_width(width) -> Int

`width` in pixels, rounded up; one above a whole number by at most 1e-4 of its size counts as that
number. Common pixel sizes and PSF widths fall on a whole number (8 × 0.13 µm / 0.08 µm = 13), and
the rounding of a camera's edges, which depends on where the image was cropped, then put the width
just above or below it: two crops of one movie were filtered with windows of different size.
"""
round_up_width(width::Float32) = ceil(Int, width * (1 - 1f-4))

"""
    dog_kernel_pair(sigma_small, sigma_large)

Return the two normalized Gaussian kernels used by `dog_kernel`, with the same odd size.
"""
function dog_kernel_pair(sigma_small::Float32, sigma_large::Float32)
    minkernelsize = 3
    kernelsize = max(minkernelsize, round_up_width(sigma_large * 4))
    # Round up to nearest odd number for symmetry when using SamePad
    kernelsize = isodd(kernelsize) ? kernelsize : kernelsize + 1
    kernel_small = gaussian_2d(sigma_small, kernelsize)
    kernel_large = gaussian_2d(sigma_large, kernelsize)
    return kernel_small, kernel_large
end

"""Half-width of the sCMOS Gaussian window, shared with photon calibration."""
variance_gaussian_window(sigma::Float32) = round_up_width(3 * sigma)

"""
    dog_filter(imagestack, args; use_gpu=args.use_gpu)

Apply DoG filter to imagestack based on args.
Uses variance-weighted filtering if sCMOS camera is provided.
For an IdealCamera or no camera, each Gaussian is normalized by its in-bounds weights
at image edges, as in the sCMOS path. Interior convolution values are left untouched.

# Arguments
- `imagestack`: Input array of image data
- `args`: Arguments with sigma values and camera
- `owned_input`: Allow in-place photon conversion on a buffer owned by the caller
  (default false; borrowed PSF-aware sCMOS input is copied).
- `use_gpu`: Filter on the GPU; the caller's backend decision, which overrides `args.use_gpu`
  (a CPU fallback must not filter on the GPU)

# Returns
- `filtered_stack`: Filtered image stack
"""
function dog_filter(imagestack::AbstractArray{<:Real}, args::GetBoxesArgs;
        use_gpu::Bool=args.use_gpu, owned_input::Bool=false)

    sigma_small = args.sigma_small
    sigma_large = args.sigma_large

    # Check if we have an sCMOS camera with variance information
    if args.camera isa SCMOSCamera
        filtered_stack = dog_filter_variance_weighted(
            imagestack, sigma_small, sigma_large, args; use_gpu, owned_input)
    else
        # Standard DoG filtering (may return CuArray if use_gpu=true)
        kernel_small, kernel_large = dog_kernel_pair(Float32(sigma_small), Float32(sigma_large))
        dog = kernel_small .- kernel_large
        if use_gpu && CUDA.functional()
            input_gpu = small_gpu = large_gpu = filtered_stack = nothing
            completed = false
            try
                input = imagestack
                if !(input isa CuArray)
                    input_gpu = CuArray(input)
                    input = input_gpu
                end
                small_gpu = CuArray(kernel_small)
                large_gpu = CuArray(kernel_large)
                filtered_stack = convolve(input, dog; use_gpu)
                nrows, ncols, _, nframes = size(input)
                backend = CUDABackend()
                kernel! = dog_border_kernel!(backend)
                kernel!(filtered_stack, input, small_gpu, large_gpu, size(dog, 1) ÷ 2;
                        ndrange=(nrows, ncols, nframes))
                KernelAbstractions.synchronize(backend)
                completed = true
            finally
                free_gpu_arrays(input_gpu, small_gpu, large_gpu,
                    completed ? nothing : filtered_stack; failed=!completed)
            end
        else
            backend = CPU()
            input = imagestack
            filtered_stack = convolve(input, dog; use_gpu=false)
            nrows, ncols, _, nframes = size(input)
            kernel! = dog_border_kernel!(backend)
            kernel!(filtered_stack, input, kernel_small, kernel_large, size(dog, 1) ÷ 2;
                    ndrange=(nrows, ncols, nframes))
            KernelAbstractions.synchronize(backend)
        end
    end

    return filtered_stack  # May be CuArray if use_gpu=true
end

"""
    dog_border_kernel!(out, img, kernel_small, kernel_large, p)

Replace only border pixels of a standard DoG convolution with the difference of the
two Gaussians normalized by their in-bounds weights. Runs on CPU and GPU, batched over
frames. If either image dimension is at most `2p`, every pixel is a border pixel.
"""
@kernel function dog_border_kernel!(out, @Const(img), @Const(kernel_small), @Const(kernel_large), p)
    i, j, f = @index(Global, NTuple)
    nrows, ncols = size(img, 1), size(img, 2)

    # KA 0.9 CPU kernels forbid return statements: skip all work for interior pixels.
    if !(p < i <= nrows - p && p < j <= ncols - p)
        k = size(kernel_small, 1)
        sum_small = 0f0
        sum_large = 0f0
        weight_small = 0f0
        weight_large = 0f0
        for b in 1:k, a in 1:k
            ii = i + a - 1 - p
            jj = j + b - 1 - p
            if 1 <= ii <= nrows && 1 <= jj <= ncols
                # Match the true-convolution flip in dog_conv_kernel!.
                @inbounds begin
                    ws = kernel_small[k + 1 - a, k + 1 - b]
                    wl = kernel_large[k + 1 - a, k + 1 - b]
                    pixel = Float32(img[ii, jj, 1, f])
                    sum_small += ws * pixel
                    sum_large += wl * pixel
                    weight_small += ws
                    weight_large += wl
                end
            end
        end
        @inbounds out[i, j, 1, f] = sum_small / weight_small - sum_large / weight_large
    end
end

"""
    supported_pixels(dead, sigma) -> BitMatrix

The pixels where the average with the narrow Gaussian `sigma` can be trusted beside dead pixels: those
whose live neighbors hold at least a quarter of its weight in the image. Deeper in a dead region the
average is that of a few pixels at the window's rim, so a molecule beside the region gave its highest
value inside it, and noise gave boxes there. Limits from 0.2 to 0.33 did the same on simulated molecules
beside regions up to 9 pixels wide; at 0.5, molecules on 2 dead columns were lost.
"""
function supported_pixels(dead::AbstractMatrix{Bool}, sigma::Float32)
    gaussian = window_gaussian(sigma, size(dead), Float32)
    held(weight) = gaussian_sums!(similar(weight), similar(weight), weight, gaussian)
    return held(Float32.(.!dead)) .>= 0.25f0 .* held(ones(Float32, size(dead)))
end

# One axis of the sCMOS filter's window. Offsets that reach past the whole image add nothing, however wide sigma is.
function window_gaussian(sigma::Float32, imagesize, T)
    reach = min(variance_gaussian_window(sigma), max(1, imagesize...) - 1)
    return T[exp(-Float32(d^2) / (2 * sigma^2)) for d in -reach:reach]
end

"""
    dog_filter_variance_weighted(imagestack, sigma_small, sigma_large, args; use_gpu=args.use_gpu)

Apply variance-weighted DoG filtering. PSF-aware sCMOS input is converted per pixel
from ADU to photons on an owned copy, with variance (readnoise / qe)^2 in photons².
Direct parameters retain the original ADU image and variance (readnoise / gain)^2.
The inverse-variance convolution is the same on CPU and GPU, to Float32 rounding.

# Arguments
- `imagestack`: Input image data (rows, cols, 1, frames)
- `sigma_small`: Sigma for small Gaussian
- `sigma_large`: Sigma for large Gaussian
- `args`: GetBoxesArgs with camera
- `use_gpu`: Filter on the GPU (the caller's backend decision; defaults to `args.use_gpu`)

# Returns
- `filtered_stack`: Variance-weighted filtered image
"""
function dog_filter_variance_weighted(imagestack::AbstractArray{<:Real},
                                       sigma_small::Real,
                                       sigma_large::Real,
                                       args::GetBoxesArgs;
                                       use_gpu::Bool=args.use_gpu,
                                       owned_input::Bool=false)
    # Get image dimensions (rows, cols, 1, frames)
    nrows, ncols, _, nframes = size(imagestack)

    # Photon detection uses (readnoise / qe)^2; direct parameters retain ADU².
    # Convert to match imagestack element type to avoid type mismatch
    variance_map = convert(Matrix{eltype(imagestack)}, get_weighting_variance(
        args.camera, (nrows, ncols); photons=args.detect_in_photons))

    input_gpu = variance_gpu = supported_gpu = filtered_small = filtered_large = nothing
    completed = false
    try
        input = imagestack
        if use_gpu && CUDA.functional()
            # Share uploads between both convolutions; neither convolution owns them.
            if !(input isa CuArray)
                input_gpu = CuArray(input)
                input = input_gpu
            elseif args.detect_in_photons && !owned_input
                input_gpu = copy(input)
                input = input_gpu
            end
        elseif args.detect_in_photons && !owned_input
            input = copy(input)
        end

        if args.detect_in_photons
            convert_detection_to_photons!(input, args.camera; use_gpu)
        end

        if use_gpu && CUDA.functional()
            variance_gpu = CuArray(variance_map)
            variance_map = variance_gpu
        end

        filtered_small = convolve_variance_weighted(input, variance_map,
                                                    Float32(sigma_small), use_gpu)
        filtered_large = convolve_variance_weighted(input, variance_map,
                                                    Float32(sigma_large), use_gpu)

        # Difference in place; ownership of the small result passes to the caller.
        filtered_small .-= filtered_large
        dead = dead_pixels(args.camera)
        if dead !== nothing    # below every threshold: no box where too little is left to average
            supported = supported_pixels(dead, Float32(sigma_small))
            use_gpu && CUDA.functional() && (supported = supported_gpu = CuArray(supported))
            filtered_small .= ifelse.(supported, filtered_small, typemin(eltype(filtered_small)))
        end
        completed = true
        return filtered_small
    finally
        free_gpu_arrays(input_gpu, variance_gpu, supported_gpu, filtered_large,
            completed ? nothing : filtered_small; failed=!completed)
    end
end

"""
    convert_detection_to_photons!(owned_input, camera; use_gpu=false)

Convert an owned detection buffer from ADU to photons per pixel, on its current device.
Scalar or map offset, gain and QE are supported. Calibration uploads are freed here;
the caller owns the input buffer and is responsible for its cleanup.
"""
function convert_detection_to_photons!(input, camera::SCMOSCamera; use_gpu::Bool=false)
    offset, gain, qe = camera.offset, camera.gain, camera.qe
    dead = dead_pixels(camera)
    if dead !== nothing    # they have no weight, but NaN times 0 is NaN: make them 0 photons
        offset, gain, qe = map((offset, gain, qe), (0, 0, 1)) do value, harmless
            ifelse.(dead, convert(eltype(value), harmless), value)
        end
    end
    offset_gpu = gain_gpu = qe_gpu = nothing
    completed = false
    try
        if use_gpu && CUDA.functional()
            if offset isa AbstractArray
                offset_gpu = CuArray(offset)
                offset = offset_gpu
            end
            if gain isa AbstractArray
                gain_gpu = CuArray(gain)
                gain = gain_gpu
            end
            if qe isa AbstractArray
                qe_gpu = CuArray(qe)
                qe = qe_gpu
            end
        end
        input .= (input .- offset) .* gain ./ qe
        completed = true
    finally
        free_gpu_arrays(offset_gpu, gain_gpu, qe_gpu; failed=!completed)
    end
    return input
end

"""
    gaussian_sums!(output, buffer, input, gaussian)

For each pixel of the matrix `input`, the sum of its neighbors times a square Gaussian window cut at
the image border. The window is the product of a row and a column factor, `gaussian[k]` for the
offset `k - 1 - length(gaussian) ÷ 2`, so the sum is done as one pass down the columns, into
`buffer`, and one along the rows. All three matrices have the same size.
"""
function gaussian_sums!(output::AbstractMatrix{T}, buffer::Matrix{T}, input::Matrix{T},
                        gaussian::Vector{T}) where T<:Real
    axes(output) == axes(buffer) == axes(input) ||
        throw(DimensionMismatch("output, buffer and input must have the same size"))
    isodd(length(gaussian)) || throw(ArgumentError("the Gaussian must have an odd length"))
    nrows, ncols = size(input)
    winsize = length(gaussian) ÷ 2
    fill!(buffer, zero(T))
    fill!(output, zero(T))
    @inbounds for j in 1:ncols, d in -winsize:winsize
        g = gaussian[d + winsize + 1]
        @simd for i in max(1, 1 - d):min(nrows, nrows - d)
            buffer[i, j] += g * input[i + d, j]
        end
    end
    @inbounds for j in 1:ncols, d in max(-winsize, 1 - j):min(winsize, ncols - j)
        g = gaussian[d + winsize + 1]
        @simd for i in 1:nrows
            output[i, j] += g * buffer[i, j + d]
        end
    end
    return output
end

"""
    variance_weighted_gaussian_kernel_batched!(output, input, variance, sigma, winsize, nrows, ncols)

Batched KernelAbstractions kernel for variance-weighted Gaussian convolution on the GPU.
Implements SMITE-style inverse variance weighting. Processes all frames in a single kernel
launch via 3D ndrange=(nrows, ncols, nframes), eliminating per-frame launch overhead.

# Arguments
- `output`: Output array (nrows, ncols, 1, nframes)
- `input`: Input array (nrows, ncols, 1, nframes)
- `variance`: Variance map (nrows, ncols)
- `sigma`: Gaussian sigma
- `winsize`: Window size (pixels)
- `nrows`: Number of rows (passed explicitly for bounds checking)
- `ncols`: Number of columns
"""
@kernel function variance_weighted_gaussian_kernel_batched!(output, input, variance, sigma, winsize, nrows, ncols)
    i, j, f = @index(Global, NTuple)

    # Window bounds
    row_start = max(1, i - winsize)
    row_end = min(nrows, i + winsize)
    col_start = max(1, j - winsize)
    col_end = min(ncols, j + winsize)

    # Accumulate variance-weighted sum
    weightsum = zero(eltype(input))
    varsum = zero(eltype(variance))

    for ii in row_start:row_end
        for jj in col_start:col_end
            # Gaussian weight
            dist_sq = Float32((ii-i)^2 + (jj-j)^2)
            gauss_weight = exp(-dist_sq / (2 * sigma^2))

            # Inverse variance weight
            inv_var_weight = gauss_weight / variance[ii, jj]

            # Accumulate
            varsum += inv_var_weight
            weightsum += inv_var_weight * input[ii, jj, 1, f]
        end
    end

    # Normalized result
    output[i, j, 1, f] = weightsum / varsum
end

"""
    convolve_variance_weighted(imagestack, variance_map, sigma, use_gpu)

Apply variance-weighted Gaussian convolution: each pixel becomes the sum of its neighbors times
`gaussian / variance`, over the sum of these weights, in a window cut at the image border. The GPU
sums the window directly in a kernel; the CPU does each sum as two one-dimensional passes
(`gaussian_sums!`), with the frames shared among the threads. They agree to Float32 rounding.

Follows same pattern as `convolve()`: stays on GPU if use_gpu=true,
letting interface.jl handle memory batching for both paths uniformly.

# Arguments
- `imagestack`: Input image (rows, cols, 1, frames) - CPU or GPU array
- `variance_map`: Variance at each pixel (rows, cols)
- `sigma`: Gaussian sigma
- `use_gpu`: Use GPU if available

# Returns
- Variance-weighted filtered image (CuArray if use_gpu, Array otherwise)
"""
function convolve_variance_weighted(imagestack::AbstractArray{T},
                                    variance_map::AbstractMatrix{T},
                                    sigma::Float32,
                                    use_gpu::Bool) where T<:Real
    nrows, ncols, _, nframes = size(imagestack)
    size(variance_map) == (nrows, ncols) || throw(DimensionMismatch(
        "the variance map is $(size(variance_map)), the image $((nrows, ncols))"))

    # Gaussian kernel window size
    winsize = variance_gaussian_window(sigma)

    if use_gpu && CUDA.functional()
        backend = CUDABackend()

        input_gpu = variance_gpu = filtered_gpu = nothing
        completed = false
        try
            input = imagestack
            variance = variance_map
            if !(input isa CuArray)
                input_gpu = CuArray(input)
                input = input_gpu
            end
            if !(variance isa CuArray)
                variance_gpu = CuArray(variance)
                variance = variance_gpu
            end
            filtered_gpu = CUDA.zeros(T, nrows, ncols, 1, nframes)
            kernel! = variance_weighted_gaussian_kernel_batched!(backend)
            kernel!(filtered_gpu, input, variance, sigma, winsize, nrows, ncols;
                    ndrange=(nrows, ncols, nframes))
            KernelAbstractions.synchronize(backend)
            completed = true
            return filtered_gpu
        finally
            free_gpu_arrays(input_gpu, variance_gpu, completed ? nothing : filtered_gpu;
                failed=!completed)
        end
    else
        filtered = similar(imagestack)
        gaussian = window_gaussian(sigma, (nrows, ncols), T)
        weight = Matrix{T}(undef, nrows, ncols)
        weight .= inv.(variance_map)
        weightsum = gaussian_sums!(similar(weight), similar(weight), weight, gaussian)
        chunks = Iterators.partition(1:nframes, max(1, cld(nframes, Threads.nthreads())))
        @sync for frames in chunks
            Threads.@spawn begin
                weighted, buffer = similar(weight), similar(weight)
                for frame in frames
                    output = @view filtered[:, :, 1, frame]
                    weighted .= weight .* @view(imagestack[:, :, 1, frame])
                    gaussian_sums!(output, buffer, weighted, gaussian)
                    output ./= weightsum
                end
            end
        end
        return filtered
    end
end


"""
    dog_conv_kernel!(out, img, w, p)

KernelAbstractions kernel for direct 2D convolution, batched over frames via
ndrange=(nrows, ncols, nframes). Zero padding of `p` on all sides; the kernel is flipped
the way NNlib.conv does (true convolution, not cross-correlation).

# Arguments
- `out`: Output array (nrows, ncols, 1, nframes)
- `img`: Input array (nrows, ncols, 1, nframes)
- `w`: Convolution kernel (K, K)
- `p`: Zero-padding on each side (K ÷ 2)
"""
@kernel function dog_conv_kernel!(out, @Const(img), @Const(w), p)
    i, j, f = @index(Global, NTuple)
    nrows, ncols = size(img, 1), size(img, 2)
    k = size(w, 1)
    acc = zero(eltype(out))
    for b in 1:k, a in 1:k
        ii = i + a - 1 - p
        jj = j + b - 1 - p
        if 1 <= ii <= nrows && 1 <= jj <= ncols
            @inbounds acc += w[k + 1 - a, k + 1 - b] * img[ii, jj, 1, f]
        end
    end
    @inbounds out[i, j, 1, f] = acc
end

"""
    convolve(imagestack, kernel; use_gpu=false)

Convolve imagestack with given kernel using NNlib on the CPU, or a KernelAbstractions
kernel on the GPU. Requires an odd square kernel, otherwise throws `ArgumentError`.
Uses plain zero padding on every side; no edge normalization.

# Arguments
- `imagestack`: Input array of image data (H, W, 1, F)
- `kernel`: Kernel to convolve with (K, K), where K is odd

# Keyword Arguments
- `use_gpu`: Whether to use GPU

# Returns
- `filtered_stack`: Convolved image stack
"""
function convolve(imagestack::AbstractArray{<:Real}, kernel::Matrix{Float32}; use_gpu = false)
    if size(kernel, 1) != size(kernel, 2) || iseven(size(kernel, 1))
        throw(ArgumentError("convolve requires an odd square kernel"))
    end

    # Reshape kernel to NNlib format: (height, width, input_channels, output_channels)
    weights = reshape(kernel, size(kernel)..., 1, 1)

    # NNlib padding: (pad_left, pad_right, pad_top, pad_bottom)
    # For symmetric "same" padding
    p = size(kernel, 1) ÷ 2
    pad = (p, p, p, p)

    if use_gpu && CUDA.functional()
        input_gpu = weights_gpu = filtered_stack = nothing
        completed = false
        try
            input = imagestack
            if !(input isa CuArray)
                input_gpu = CuArray(input)
                input = input_gpu
            end
            weights_gpu = CuArray(weights)
            nrows, ncols, _, nframes = size(input)
            filtered_stack = CUDA.zeros(eltype(input), nrows, ncols, 1, nframes)
            backend = CUDABackend()
            kernel! = dog_conv_kernel!(backend)
            kernel!(filtered_stack, input, weights_gpu, p;
                    ndrange=(nrows, ncols, nframes))
            KernelAbstractions.synchronize(backend)
            completed = true
        finally
            free_gpu_arrays(input_gpu, weights_gpu, completed ? nothing : filtered_stack;
                failed=!completed)
        end
    else
        # NNlib.conv CPU implementation
        filtered_stack = NNlib.conv(imagestack, weights; pad=pad, stride=1)
    end

    return filtered_stack  # Returns CuArray if use_gpu, Array otherwise
end
