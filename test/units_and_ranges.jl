using Test, SMLMBoxer, SMLMData, SMLMSim, Random
using MicroscopePSFs: GaussianPSF

boxes(roi) = sort(collect(zip(Int.(roi.y_corners), Int.(roi.x_corners), Int.(roi.frame_indices))))

@testset "Units and ranges" begin
    Random.seed!(20)
    n = 48
    emitters = [Emitter2DFit{Float64}(x, y, 2000.0, 0.0, 0.0, 0.0, 0.0, 0.0; frame=1)
        for (x, y) in ((1.15, 1.25), (3.65, 1.55), (2.35, 3.85))]
    ideal = IdealCamera(n, n, 0.1)
    image, _ = gen_images(BasicSMLD(emitters, ideal, 1, 1), GaussianPSF(0.13); bg=10.0,
        poisson_noise=true)
    scmos(pixel_size, readnoise) = SCMOSCamera(n, n, pixel_size, readnoise;
        offset=100.0, gain=0.5, qe=0.8)
    adu = image .* 0.8 ./ 0.5 .+ 100
    find(im, camera; kw...) = boxes(first(getboxes(im, camera; backend=:cpu, kw...)))
    expected = find(image, ideal; psf_sigma=0.13, min_photons=500)
    @test length(expected) == 3

    @testset "micrometers and nanometers give the same boxes" begin
        for pixel_size in (100.0, 100f0, 100)
            @test find(image, IdealCamera(n, n, pixel_size); psf_sigma=130, min_photons=500) ==
                expected
        end
        @test find(adu, scmos(100.0, 1.5); psf_sigma=130, min_photons=500) ==
            find(adu, scmos(0.1, 1.5); psf_sigma=0.13, min_photons=500) == expected
    end

    @testset "a psf_sigma in another unit than the camera is refused" begin
        # Nanometers with a micrometer camera took minutes on this image; micrometers with a
        # nanometer camera gave no boxes.
        for (camera, psf_sigma) in ((ideal, 130), (scmos(0.1, 1.5), 130),
                (IdealCamera(n, n, 100.0), 0.13), (scmos(100.0, 1.5), 0.13))
            err = try
                getboxes(image, camera; psf_sigma, backend=:cpu)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            message = sprint(showerror, err)
            @test occursin("psf_sigma=$(Float64(psf_sigma))", message)
            @test occursin("same unit", message)
        end
        # The direct interface takes any width.
        @test getboxes(image; sigma_small=0.1, sigma_large=0.17, backend=:cpu) isa Tuple
        @test_logs (:warn, r"0.2 pixels.*same unit") getboxes(image, ideal; psf_sigma=0.02,
            backend=:cpu)
        # A camera counted in pixels with psf_sigma in micrometers finds nothing: it warns.
        @test_logs (:warn, r"0.13 pixels.*pixel size of 1.0") getboxes(image,
            IdealCamera(n, n, 1.0); psf_sigma=0.13, backend=:cpu)
        @test_logs getboxes(image, ideal; psf_sigma=0.13, backend=:cpu)
    end

    @testset "the size of a uniform read noise does not change the boxes" begin
        for readnoise in (1e-30, 1e-18, 1e-6, 1.5, 1e18, 1e30), mapped in (false, true),
                kw in ((psf_sigma=0.13, min_photons=500), (sigma_small=1.3, sigma_large=2.6, minval=60))
            camera = scmos(0.1, mapped ? fill(readnoise, n, n) : readnoise)
            @test find(adu, camera; kw...) == expected
        end
        # Ratios are kept when a map is rescaled, whatever its size.
        map1 = 1 .+ 4 .* rand(n, n)
        reference = SMLMBoxer.get_weighting_variance(scmos(0.1, map1), (n, n); photons=true)
        @test reference == SMLMBoxer.get_variance_map(scmos(0.1, map1), (n, n); photons=true)
        small = SMLMBoxer.get_weighting_variance(scmos(0.1, 1e-20 .* map1), (n, n); photons=true)
        @test small ./ small[1] ≈ reference ./ reference[1] rtol=1e-5
        @test find(adu, scmos(0.1, 1e-20 .* map1); psf_sigma=0.13, min_photons=500) ==
            find(adu, scmos(0.1, map1); psf_sigma=0.13, min_photons=500)
        # A region far above the rest keeps the spot inside it.
        high = fill(1.5, n, n)
        high[1:24, 1:24] .= 1e20
        @test find(adu, scmos(0.1, high); psf_sigma=0.13, min_photons=500) == expected
        # Any map whose variances are finite and at least 1e-30 is used as it is.
        tiny = fill(1e-14, n, n); tiny[17, 17] = 1e-13; tiny[1, 1] = 1.0
        @test SMLMBoxer.get_weighting_variance(scmos(0.1, tiny), (n, n)) ==
            SMLMBoxer.get_variance_map(scmos(0.1, tiny), (n, n))
        # Out-of-range values, even on more than half the map, leave the other pixels' weights.
        for extreme in (1e20, 1e-20)
            mostly = 1.5 .* exp.(0.35 .* randn(n, n))
            ordinary = SMLMBoxer.get_variance_map(scmos(0.1, mostly), (n, n))
            mostly[:, 1:30] .= extreme
            weighting = SMLMBoxer.get_weighting_variance(scmos(0.1, mostly), (n, n))
            @test weighting[:, 31:end] == ordinary[:, 31:end]
            @test all(isfinite, weighting) && all(isfinite, 1 ./ weighting)
        end
        # One pixel far below the rest: the weights stay finite.
        map1[5, 5] = 1e-25
        @test all(isfinite, 1 ./ SMLMBoxer.get_weighting_variance(scmos(0.1, map1), (n, n)))
    end

    @testset "min_photons counts photons before the quantum efficiency" begin
        # One noise-free spot of 500 photoelectrons on a background of 5, centered on a pixel, in counts.
        n, sigma = 33, 1.3
        spot = [500 / (2pi * sigma^2) * exp(-((r - 17)^2 + (c - 17)^2) / (2sigma^2)) for r in 1:n, c in 1:n]
        counts = Float32.((spot .+ 5) ./ 0.5 .+ 100)
        for qe in (1.0, 0.8, 0.5)
            camera = SCMOSCamera(n, n, 0.1, 1.5; offset=100.0, gain=0.5, qe)
            nboxes(electrons) = length(first(getboxes(counts, camera; psf_sigma=0.13,
                min_photons=electrons / qe, boxsize=9, backend=:cpu)))
            @test nboxes(450) == 1
            @test nboxes(550) == 0
        end
    end

    @testset "a GPU batch stays below 2^31 pixels" begin
        @test SMLMBoxer.gpu_batch_cap(10_000, 512^2) == 8191
        @test SMLMBoxer.gpu_batch_cap(8191, 512^2) == 8191
        @test SMLMBoxer.gpu_batch_cap(100, 512^2) == 100
        @test SMLMBoxer.gpu_batch_cap(3, 2^32) == 1  # one frame is always tried
        # The last block of 1024 threads also stays below 2^31.
        for side in (116, 181, 512, 2048)
            pixels = SMLMBoxer.gpu_batch_cap(typemax(Int), side^2) * side^2
            @test pixels + 1024 < 2^31 <= pixels + side^2 + 1024
        end
    end
end
