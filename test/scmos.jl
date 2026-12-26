# sCMOS cameras: scalar and per-pixel calibration and the
# variance-weighted DoG path, on the CPU backend.
using Test, SMLMBoxer, SMLMData, Random
using SMLMSim
using MicroscopePSFs: GaussianPSF

# Noise-free counts for exact thresholds. SMLMSim has no noise-free counts primitive, so this
# applies the camera model here; the testset below ties that model to SMLMSim's own noise model.
function threshold_spots(camera; sigma=0.13, photons=500.0)
    emitters = [Emitter2DFit{Float64}((col-0.5)*0.1, 1.65, photons,
        0., 0., 0., 0., 0.; frame=1) for col in (17, 49)]
    image, _ = gen_images(BasicSMLD(emitters, camera, 1, 1), GaussianPSF(sigma);
        sampling=32, threaded=false)
    return Float32.(image .* camera.qe ./ camera.gain .+ camera.offset)
end

@testset "Item 7: counts convention matches SMLMSim's sCMOS noise model" begin
    # SMLMSim renders photons, then applies QE, shot noise, read noise, gain (electrons per
    # count) and offset. On a camera with gain, offset and QE maps, spots at three times the
    # photon threshold are all found and spots at a third of it are not. An inverted gain
    # convention would read every spot (qe / gain)^2 = 4 times brighter and find the dim ones.
    Random.seed!(20261109)
    n = 64
    gain = 0.45 .* (1 .+ 0.05 .* randn(n, n))
    offset = 100 .+ 3 .* randn(n, n)
    qe = min.(0.9 .* (1 .+ 0.03 .* randn(n, n)), 1.0)
    camera = SCMOSCamera(n, n, 0.1, 1.6; gain, offset, qe)
    threshold = 600.0
    sites = vec([(row, col) for row in 8:16:56, col in 8:16:56])
    bright, dim = sites[1:2:end], sites[2:2:end]
    emitter(site, photons) = Emitter2DFit{Float64}((site[2] - 0.5) * 0.1, (site[1] - 0.5) * 0.1,
        photons, 0., 0., 0., 0., 0.; frame=1)
    emitters = vcat([emitter(s, 3threshold) for s in bright], [emitter(s, threshold / 3) for s in dim])
    image, _ = gen_images(BasicSMLD(emitters, camera, 1, 1), GaussianPSF(0.135);
        bg=10.0, camera_noise=true, threaded=false)
    rois, _ = getboxes(Float32.(image), camera; psf_sigma=0.135, min_photons=threshold, backend=:cpu)
    centers = [(rois.y_corners[i] + 3, rois.x_corners[i] + 3) for i in eachindex(rois.frame_indices)]
    near(a, b, d) = abs(a[1] - b[1]) <= d && abs(a[2] - b[2]) <= d
    @test length(centers) == length(bright)
    @test all(s -> any(c -> near(c, s, 1), centers), bright)
    @test !any(s -> any(c -> near(c, s, 2), centers), dim)
end

@testset "Item 7: photon threshold on both halves of a gain map" begin
    gain = fill(0.4, 33, 65); gain[:, 33:end] .= 0.5
    camera = SCMOSCamera(65, 33, 0.1, 1.6; gain)
    image = threshold_spots(camera)
    original = copy(image)
    for (threshold, expected) in ((495., 2), (505., 0))
        roi, _ = getboxes(image, camera; psf_sigma=0.13, min_photons=threshold, backend=:cpu)
        @test length(roi) == expected
        if expected == 2
            @test roi.x_corners == [14, 46]
            @test roi.y_corners == [14, 14]
        end
        for i in eachindex(roi.frame_indices)
            row, col = roi.y_corners[i], roi.x_corners[i]
            @test roi.data[:, :, i] == original[row:row+6, col:col+6, 1]
        end
        @test roi.camera === camera
        @test image == original
    end
    stack = repeat(image, 1, 1, 3)
    original_stack = copy(stack)
    args = SMLMBoxer.GetBoxesArgs(; imagestack=stack, camera, psf_sigma=0.13,
        min_photons=495., backend=:cpu)
    for cap in (1, 3)
        coords, batch_size, _, memory = SMLMBoxer._process_with_batching(
            SMLMBoxer.reshape_for_flux(stack), args, 5, typemax(Int);
            use_gpu=false, max_batch_frames=cap)
        @test [c[:, 1:3] for c in coords] ==
            [Float32[17 17 f; 17 49 f] for f in 1:3]
        @test stack == original_stack
        @test memory == batch_size * 33 * 65 * sizeof(Float32) * 9
    end
end

@testset "Item 7: scalar/map offset, gain and QE; raw ADU boxes" begin
    halves = fill(0.4, 33, 65); halves[:, 33:end] .= 0.5
    qe_map = fill(0.6, 33, 65); qe_map[:, 33:end] .= 0.9
    offset_map = fill(-25., 33, 65); offset_map[:, 33:end] .= 100.
    for gain in (0.46, halves), qe in (0.72, qe_map), offset in (-10., offset_map)
        camera = SCMOSCamera(65, 33, 0.1, 1.6; gain, qe, offset)
        image = threshold_spots(camera)
        original = copy(image)
        for (threshold, expected) in ((495., 2), (505., 0))
            roi, _ = getboxes(image, camera; psf_sigma=0.13, min_photons=threshold, backend=:cpu)
            @test length(roi) == expected
            @test roi.camera === camera
            @test image == original
            for i in eachindex(roi.frame_indices)
                row, col = roi.y_corners[i], roi.x_corners[i]
                @test roi.data[:, :, i] == original[row:row+6, col:col+6, 1]
            end
        end
        # Direct parameters still filter the supplied ADU with ADU² variance.
        args = SMLMBoxer.GetBoxesArgs(; imagestack=image, camera, backend=:cpu)
        stack = SMLMBoxer.reshape_for_flux(image)
        variance = Float32.(ones(33, 65) .* (camera.readnoise ./ camera.gain).^2)
        small = SMLMBoxer.convolve_variance_weighted(stack, variance, 1f0, false)
        large = SMLMBoxer.convolve_variance_weighted(stack, variance, 2f0, false)
        @test SMLMBoxer.dog_filter(stack, args; use_gpu=false) == small .- large
        photon_variance = SMLMBoxer.get_variance_map(camera, (33, 65); photons=true)
        @test photon_variance ≈ ones(33, 65) .* (camera.readnoise ./ camera.qe).^2
        @test eltype(photon_variance) == Float32
    end
end

@testset "Dead pixels are left out of the detection" begin
    # The mark of a dead pixel: 0 or NaN in the gain or the QE map, or an offset or a read noise that is
    # not finite. Any other gain out of range counts too.
    n = 33
    background = 10 .+ 3 .* randn(MersenneTwister(5), n, n)
    molecule = [2000 / (2pi * 1.3^2) * exp(-((r - 17)^2 + (c - 17)^2) / (2 * 1.3^2)) for r in 1:n, c in 1:n]
    calibration() = (readnoise=fill(1.5, n, n), offset=fill(100.0, n, n), gain=fill(0.5, n, n), qe=fill(0.8, n, n))
    scmos(c) = SCMOSCamera(n, n, 0.1, c.readnoise; c.offset, c.gain, c.qe)
    counts(photons, dead, recorded) = (im = Float32.(photons .* 0.8 ./ 0.5 .+ 100); view(im, dead...) .= recorded; im)
    find(im, camera; kw...) = (b = first(getboxes(im, camera; backend=:cpu, kw...)); tuple.(b.y_corners .+ 3, b.x_corners .+ 3))
    photon_way, direct_way = (psf_sigma=0.13, min_photons=500), (sigma_small=1.3, sigma_large=2.6, minval=60)

    @testset "$field = $bad" for (field, bad) in ((:gain, 0.0), (:gain, NaN), (:gain, -0.5), (:gain, Inf),
            (:offset, NaN), (:offset, -Inf), (:readnoise, Inf), (:readnoise, NaN), (:qe, 0.0), (:qe, NaN))
        c = calibration(); c[field][17, 18] = bad
        for kw in (photon_way, direct_way), recorded in (0, 100, 65535, NaN, Inf, -Inf)
            # Beside the center of a molecule: its box stays, within a pixel, and is the only one.
            boxes = find(counts(background .+ molecule, (17, 18), recorded), scmos(c); kw...)
            @test length(boxes) == 1 && maximum(abs.(only(boxes) .- (17, 17))) <= 1
            @test isempty(find(counts(background, (17, 18), recorded), scmos(c); kw...))
        end
        # Marking it matters: the same pixel, bright and not marked, gives a box of its own.
        @test !isempty(find(counts(background, (17, 18), 65535), scmos(calibration()); photon_way...))
        # What the other maps say at a dead pixel does not matter.
        c.qe[17, 18] = 0; field === :readnoise || (c.readnoise[17, 18] = NaN)
        @test length(find(counts(background .+ molecule, (17, 18), 0), scmos(c); photon_way...)) == 1
    end

    # A dead region wider than the filter's windows gives no box, whatever it recorded.
    c = calibration(); region = (6:28, 6:28); c.gain[region...] .= 0
    stripes = 100 .+ 60000 .* (isodd.(6:28) .& isodd.((6:28)'))
    for kw in (photon_way, direct_way)
        @test isempty(find(counts(background, region, stripes), scmos(c); kw...))
    end
    everywhere = find(counts(background, region, stripes), scmos(c); direct_way..., minval=-Inf)
    @test !isempty(everywhere) && !any(p -> all(in(7:27), p), everywhere)    # one pixel inside, or outside

    # A molecule beside dead pixels too many to average across keeps its box, and gets no other.
    rng = MersenneTwister(6)
    of_noise = 0
    for dead in ((13:21, 18:26), (1:n, 18:22), (1:n, 18:26))
        wide = calibration(); wide.gain[dead...] .= 0; beside = scmos(wide)
        noisy(photons) = photons .+ sqrt.(photons) .* randn(rng, n, n)
        for kw in (photon_way, direct_way), _ in 1:20
            boxes = find(counts(noisy(10 .+ molecule), dead, 65535), beside; kw...)
            @test length(boxes) == 1 && maximum(abs.(only(boxes) .- (17, 17))) <= 1
        end
        # Bright background alone, with a threshold near its noise: 100 frames.
        stack = cat((counts(noisy(fill(200.0, n, n)), dead, 0) for _ in 1:100)...; dims=3)
        of_noise += length(find(stack, beside; psf_sigma=0.13, min_photons=400))
    end
    @test of_noise <= 25    # 91 without the rule

    # A number that is not finite is accepted at a dead pixel, and refused with its place at any other.
    c = calibration(); c.gain[17, 18] = 0; c.gain[4, 5] = NaN; camera = scmos(c)
    movie = repeat(counts(background .+ molecule, (17, 18), 0), 1, 1, 3); clean = first(getboxes(movie, camera; backend=:cpu, photon_way...))
    movie[17, 18, :] .= (NaN32, Inf32, -Inf32); movie[4, 5, 1] = NaN32
    for (image, kw) in Iterators.product((movie, Float64.(movie), view(movie, :, :, 1:3), PermutedDimsArray(permutedims(movie, (2, 1, 3)), (2, 1, 3))), (photon_way, direct_way))
        before = copy(image)
        b = first(getboxes(image, camera; backend=:cpu, kw...))
        @test length(b) == 3 && isequal(image, before)    # the caller's image stays as it was
        kw === photon_way && @test (b.x_corners, b.y_corners, b.frame_indices) == (clean.x_corners, clean.y_corners, clean.frame_indices)
        @test all(k -> isequal(b.data[:, :, k], Float32.(image[range(b.y_corners[k]; length=7), range(b.x_corners[k]; length=7), b.frame_indices[k]])), 1:3)
    end
    doubles = Float64.(movie); doubles[17, 18, 2] = 1e300    # finite, and beyond Float32's range
    @test length(first(getboxes(doubles, camera; backend=:cpu, photon_way...))) == 3
    refusal(image) = (e = try getboxes(image, camera; backend=:cpu, photon_way...) catch e e end; e isa ArgumentError ? sprint(showerror, e) : e)
    movie[20, 21, 2] = NaN32; movie[30, 31, 3] = Inf32
    @test occursin("2 non-finite pixels; first (row, col, frame) = (20, 21, 2)", refusal(movie))
    doubles[20, 21, 3] = 1e300
    @test occursin("1 finite pixels outside Float32's range", refusal(doubles)) && occursin("(20, 21, 3)", refusal(doubles))

    # The number of dead pixels is named once per camera.
    c = calibration(); c.gain[region...] .= 0; camera = scmos(c); im = counts(background, region, 0)
    logger = Test.TestLogger()
    Base.CoreLogging.with_logger(logger) do
        find(im, camera; photon_way...); find(im, camera; direct_way...)
    end
    @test count(l -> occursin("529 of 1089 camera pixels are left out", l.message), logger.logs) == 1
    @test_logs find(im, scmos(calibration()); photon_way...)

    # A camera in which nothing is left is refused.
    for (field, bad) in ((:gain, 0.0), (:gain, NaN), (:offset, NaN), (:offset, Inf), (:readnoise, NaN), (:readnoise, Inf), (:qe, 0.0)),
            mapped in (false, true),
            kw in (photon_way, direct_way)
        field === :qe && !mapped && continue    # one QE for the chip is no mark: test/restored_bugs.jl
        value = mapped ? fill(bad, n, n) : bad
        camera = scmos(merge(calibration(), NamedTuple{(field,)}((value,))))
        err = try find(im, camera; kw...) catch e e end
        @test err isa ArgumentError && occursin("no usable pixel", sprint(showerror, err))
    end
end

@testset "New API with SCMOSCamera (scalar params)" begin
    # Test image
    image = zeros(Float32, 100, 100)
    image[20, 50] = 10

    # Create SCMOSCamera with scalar parameters
    pixel_size = 0.1f0
    camera = SCMOSCamera(
        100,  # npixels_x
        100,  # npixels_y
        pixel_size,  # pixel size
        5.0f0,  # readnoise
        offset = 100.0f0,
        gain = 2.0f0,
        qe = 0.9f0
    )

    (roi_batch, info) = getboxes(
        image, camera;
        boxsize = 5,
        overlap = 3.0,
        sigma_small = 1.0,
        sigma_large = 2.0,
        minval = 0.1,
        backend = :cpu
    )

    # Should detect the peak
    @test size(roi_batch.data, 3) >= 1
    @test length(roi_batch) >= 1

    # Camera should be SCMOSCamera with correct parameters
    @test roi_batch.camera isa SCMOSCamera
    @test roi_batch.camera === camera
    @test roi_batch.camera.offset == 100.0f0
    @test roi_batch.camera.gain == 2.0f0

    # BoxesInfo should be valid
    @test info isa BoxesInfo
    @test info.elapsed_s > 0
end

@testset "sCMOS variance-weighted detection (per-pixel)" begin
    # Create image with two spots of equal intensity
    image = zeros(Float32, 100, 100)
    image[30, 30] = 100.0  # Spot in low-noise region
    image[70, 70] = 100.0  # Spot in high-noise region

    # Create per-pixel readnoise map
    readnoise_map = 2.0f0 .* ones(Float32, 100, 100)
    # Make one region very noisy
    readnoise_map[60:80, 60:80] .= 20.0f0  # 10x more noise

    pixel_size = 0.1f0
    camera = SCMOSCamera(
        100,  # npixels_x
        100,  # npixels_y
        pixel_size,  # pixel size
        readnoise_map,  # per-pixel readnoise
        offset = 100.0f0,
        gain = 2.0f0,
        qe = 0.9f0
    )

    (roi_batch, info) = getboxes(
        image, camera;
        boxsize = 7,
        overlap = 3.0,
        sigma_small = 1.0,
        sigma_large = 2.0,
        minval = 0.5,  # Threshold to potentially reject noisy spot
        backend = :cpu
    )

    # With variance weighting, the low-noise spot should be detected
    # The high-noise spot may or may not be detected depending on threshold
    @test size(roi_batch.data, 3) >= 1
    @test length(roi_batch) >= 1

    # Verify camera has correct per-pixel calibration
    @test roi_batch.camera isa SCMOSCamera
    @test roi_batch.camera.readnoise isa AbstractArray
    @test size(roi_batch.camera.readnoise) == (100, 100)  # Full image readnoise map

    # BoxesInfo should be valid
    @test info isa BoxesInfo
    @test info.elapsed_s > 0
end

# The definition of the weighted filter, one pixel at a time in Float64.
function direct_weighted_gaussian(image, variance, sigma)
    w = ceil(Int, 3 * sigma)
    rows, cols = axes(image)
    return [
        begin
            window = [(ii, jj) for ii in max(1, i-w):min(last(rows), i+w), jj in max(1, j-w):min(last(cols), j+w)]
            weights = [exp(-((ii-i)^2 + (jj-j)^2) / (2 * Float64(sigma)^2)) / Float64(variance[ii, jj]) for (ii, jj) in window]
            sum(weights .* [Float64(image[ii, jj]) for (ii, jj) in window]) / sum(weights)
        end for i in rows, j in cols
    ]
end

@testset "CPU weighted filter equals the direct sum over its window" begin
    rng = Xoshiro(5)
    # 5 x 40 and 9 x 1 are smaller than the window; 11 frames are shared unevenly among threads.
    for dims in ((33, 21), (5, 40), (9, 1), (1, 1)), sigma in (0.4f0, 1.3f0, 2.6f0)
        variance = Float32.(1 .+ rand(rng, dims...))
        variance[rand(rng, dims...) .< 0.1] .= 400f0
        images = 100f0 .+ 10f0 .* randn(rng, Float32, dims..., 1, 11)
        original = copy(images)
        filtered = SMLMBoxer.convolve_variance_weighted(images, variance, sigma, false)
        reference = stack(direct_weighted_gaussian(images[:, :, 1, f], variance, sigma) for f in 1:11)
        @test size(filtered) == size(images)
        @test maximum(abs, filtered[:, :, 1, :] .- reference) < 1e-4
        @test images == original
        # A frame's result does not depend on the frames beside it.
        @test SMLMBoxer.convolve_variance_weighted(images[:, :, :, 7:7], variance, sigma, false) == filtered[:, :, :, 7:7]
        @test SMLMBoxer.convolve_variance_weighted(@view(images[:, :, :, 2:3]), variance, sigma, false) == filtered[:, :, :, 2:3]
    end

    # Weights at both limits of `get_weighting_variance`, 60 orders of magnitude apart.
    variance = ones(Float32, 33, 21)
    variance[1:16, :] .= 1f30
    variance[20, 11] = 1f-30
    image = 1f5 .* rand(rng, Float32, 33, 21, 1, 1)
    filtered = SMLMBoxer.convolve_variance_weighted(image, variance, 2.6f0, false)
    @test all(isfinite, filtered)
    reference = direct_weighted_gaussian(image[:, :, 1, 1], variance, 2.6f0)
    @test maximum(abs, filtered[:, :, 1, 1] ./ reference .- 1) < 1e-5

    # A sigma far wider than the image gives each frame's weighted mean, at once and in little memory.
    variance = Float32.(1 .+ rand(rng, 33, 21))
    wide = SMLMBoxer.convolve_variance_weighted(image, variance, 1f9, false)
    weighted_mean = sum(Float64.(image[:, :, 1, 1]) ./ variance) / sum(1 ./ Float64.(variance))
    @test maximum(abs, wide ./ weighted_mean .- 1) < 1e-5
    @test (@allocated SMLMBoxer.convolve_variance_weighted(image, variance, 1f9, false)) < 10^6

    double = 100 .+ randn(rng, 33, 21, 1, 2)
    @test SMLMBoxer.convolve_variance_weighted(double, ones(33, 21), 1.3f0, false) isa Array{Float64,4}
    @test size(SMLMBoxer.convolve_variance_weighted(image[:, :, :, 1:0], variance, 1.3f0, false)) == (33, 21, 1, 0)
    @test_throws DimensionMismatch SMLMBoxer.convolve_variance_weighted(image, ones(Float32, 32, 21), 1.3f0, false)
    @test_throws ArgumentError SMLMBoxer.gaussian_sums!(ones(3, 3), ones(3, 3), ones(3, 3), ones(2))
end
