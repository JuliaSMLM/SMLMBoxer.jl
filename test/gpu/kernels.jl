using Test, SMLMBoxer, SMLMData, CUDA, Random, NNlib, KernelAbstractions

@testset "GPU kernels match the CPU" begin
    # The GPU DoG conv and maxpool are KernelAbstractions kernels (no cuDNN); compare
    # them against the NNlib CPU path they replaced.
    Random.seed!(42)
    x = SMLMBoxer.reshape_for_flux(rand(Float32, 64, 64, 5))
    dog = SMLMBoxer.dog_kernel(1.3f0, 2.6f0)

    # Convolution: KA kernel (GPU) vs NNlib (CPU)
    conv_cpu = SMLMBoxer.convolve(x, dog; use_gpu = false)
    conv_gpu = Array(SMLMBoxer.convolve(x, dog; use_gpu = true))
    @test isapprox(conv_cpu, conv_gpu; atol = 1.0f-4)  # observed max |diff| is 6.7e-6

    # Symmetric DoG kernels cannot detect a missing kernel flip.
    asymmetric = rand(MersenneTwister(17), Float32, 5, 5)
    asymmetric_cpu = SMLMBoxer.convolve(x, asymmetric; use_gpu = false)
    asymmetric_gpu = Array(SMLMBoxer.convolve(x, asymmetric; use_gpu = true))
    # Elementwise (values near 5; a missing flip differs by order 1)
    @test maximum(abs.(asymmetric_cpu .- asymmetric_gpu)) < 1.0f-4

    # Max pooling: KA kernel (GPU) vs NNlib (CPU), odd (5) and even (4) windows,
    # on the same CPU-filtered input.
    y = copy(conv_cpu)
    y[32, 32, 1, 1] = NaN32
    y_gpu = CuArray(y)
    for k in (5, 4)
        max_cpu = SMLMBoxer.genlocalmaximage(y, k; minval = 0.0, use_gpu = false)
        max_gpu = Array(SMLMBoxer.genlocalmaximage(y, k; minval = 0.0, use_gpu = true))
        @test isequal(max_cpu, max_gpu)

        # Also compare the raw (unmasked) max window, not only the thresholded image
        plo = (k - 1) ÷ 2
        pad = isodd(k) ? (k ÷ 2, k ÷ 2, k ÷ 2, k ÷ 2) : (plo, k ÷ 2, plo, k ÷ 2)
        raw_cpu = NNlib.maxpool(y, (k, k); pad = pad, stride = 1)
        raw_gpu = CUDA.zeros(Float32, size(y))
        kernel! = SMLMBoxer.localmax_kernel!(CUDABackend())
        kernel!(raw_gpu, y_gpu, plo, k; ndrange = size(y)[[1, 2, 4]])
        KernelAbstractions.synchronize(CUDABackend())
        @test isequal(raw_cpu, Array(raw_gpu))
    end
end

@testset "Non-finite input errors propagate on GPU and auto" begin
    for storage in (identity, CuArray), backend in (:cpu, :gpu, :auto), bad in (NaN32, Inf32)
        image = zeros(Float32, 32, 32, 3)
        image[4, 5, 2] = bad
        image[6, 7, 3] = bad
        input = storage(image)
        try
            logs, err = Test.collect_test_logs() do
                try
                    getboxes(input; backend)
                    nothing
                catch e
                    e
                end
            end
            @test err isa ArgumentError
            @test occursin("2 non-finite pixels", sprint(showerror, err))
            @test occursin("(4, 5, 2)", sprint(showerror, err))
            @test !any(log -> log.message == "GPU processing failed; using the CPU", logs)
            @test isequal(Array(input), image)  # caller storage survives the error
        finally
            input isa CuArray && CUDA.unsafe_free!(input)
        end
    end
    # Force three batches. The count and first coordinate refer to the entire stack.
    image = zeros(Float32, 32, 32, 3)
    image[4, 5, 2] = NaN32
    image[6, 7, 3] = Inf32
    args = SMLMBoxer.GetBoxesArgs(; imagestack=image, backend=:gpu)
    coords, _, _, _ = SMLMBoxer._process_with_batching(SMLMBoxer.reshape_for_flux(image), args,
        5, typemax(Int); use_gpu=true, max_batch_frames=1)
    SMLMBoxer.release_gpu_memory()
    @test coords === nothing
    err = try SMLMBoxer.validate_finite_pixels(image) catch e e end
    @test err isa ArgumentError
    @test occursin("2 non-finite pixels", sprint(showerror, err))
    @test occursin("(4, 5, 2)", sprint(showerror, err))
end

@testset "Standard DoG borders match the CPU and preserve GPU interiors" begin
    image = 50f0 .+ rand(MersenneTwister(42), Float32, 64, 64, 4)
    x = SMLMBoxer.reshape_for_flux(image)
    args = SMLMBoxer.GetBoxesArgs(; imagestack = image,
        sigma_small = 1.3, sigma_large = 2.6, backend = :cpu)
    dog = SMLMBoxer.dog_kernel(1.3f0, 2.6f0)
    filtered_cpu = SMLMBoxer.dog_filter(x, args; use_gpu = false)
    filtered_gpu = Array(SMLMBoxer.dog_filter(x, args; use_gpu = true))
    original_gpu = Array(SMLMBoxer.convolve(CuArray(x), dog; use_gpu = true))

    p = size(dog, 1) ÷ 2
    interior = (p + 1):(64 - p)
    border = [i <= p || i > 64 - p || j <= p || j > 64 - p
              for i in 1:64, j in 1:64, _ in 1:1, _ in 1:4]
    @test all(isapprox.(filtered_gpu[interior, interior, :, :],
        filtered_cpu[interior, interior, :, :]; atol = 1f-4, rtol = 0))
    @test all(isapprox.(filtered_gpu[border], filtered_cpu[border]; atol = 1f-4, rtol = 0))
    @test filtered_gpu[interior, interior, :, :] == original_gpu[interior, interior, :, :]
end

@testset "The sCMOS filter gives the same on the GPU and the CPU, with maps" begin
    rng = MersenneTwister(43); n = 64
    readnoise = 1.5f0 .* exp.(0.35f0 .* randn(rng, Float32, n, n))
    readnoise[20, 30] = 20; readnoise[40, 41] = Inf32; readnoise[41, 20] = NaN32
    offset = 100 .+ 3 .* randn(rng, Float32, n, n)
    gain = 0.5f0 .* (1 .+ 0.05f0 .* randn(rng, Float32, n, n))
    # Dead pixels: single ones, and a corner wider than the filter's windows.
    offset[10, 50] = NaN32; gain[50, 10] = 0; gain[51, 12] = NaN32; gain[1:20, 1:20] .= 0
    qe = 0.7f0 .+ 0.1f0 .* rand(rng, Float32, n, n); qe[30, 20] = 0; qe[45, 45] = NaN32
    camera = SCMOSCamera(n, n, 0.1f0, readnoise; offset, gain, qe)
    adu = 120 .+ 5 .* randn(rng, Float32, n, n, 3)
    x = SMLMBoxer.reshape_for_flux(adu)
    for settings in ((psf_sigma = 0.13,), (sigma_small = 0.7, sigma_large = 2.6))
        args = SMLMBoxer.GetBoxesArgs(; imagestack = adu, camera, backend = :cpu, settings...)
        cpu = SMLMBoxer.dog_filter(x, args; use_gpu = false)
        gpu = Array(SMLMBoxer.dog_filter(x, args; use_gpu = true))
        found = isfinite.(cpu)
        @test 1 < count(!, found) < 3 * 20^2 && all(==(-Inf32), cpu[.!found]) && isfinite.(gpu) == found
        @test maximum(abs, cpu[found]) > 1
        @test maximum(abs, gpu[found] .- cpu[found]) < 1f-3    # of averages near 40 photons or 120 counts
        # The whole call, with a threshold in the noise.
        threshold = haskey(settings, :psf_sigma) ? (min_photons = 60,) : (minval = 5,)
        corners(b) = collect(zip(b.x_corners, b.y_corners, b.frame_indices))
        boxes = [first(getboxes(adu, camera; backend, settings..., threshold...)) for backend in (:cpu, :gpu)]
        @test length(boxes[1]) > 20 && corners(boxes[1]) == corners(boxes[2])
        # What a dead pixel recorded does not matter, on the host or on the GPU; at any other pixel it does.
        strange = copy(adu); strange[10, 50, :] .= (NaN32, Inf32, -Inf32); strange[5, 5, 2] = NaN32
        for storage in (identity, CuArray), backend in (:cpu, :gpu)
            input = storage(strange)
            b = first(getboxes(input, camera; backend, settings..., threshold...))
            @test corners(b) == corners(boxes[1]) && isequal(Array(input), strange)
            bad = copy(strange); bad[30, 31, 3] = NaN32
            err = try getboxes(storage(bad), camera; backend, settings..., threshold...) catch e e end
            @test err isa ArgumentError && occursin("1 non-finite pixels; first (row, col, frame) = (30, 31, 3)", sprint(showerror, err))
        end
    end
end
