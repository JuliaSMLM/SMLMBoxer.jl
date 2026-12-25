using Test, SMLMBoxer, SMLMData, SMLMSim
using MicroscopePSFs: GaussianPSF

@testset "Where an image was cropped does not change the filter" begin
    window_sizes(camera, psf_sigma) = begin
        args = SMLMBoxer.GetBoxesArgs(; imagestack=zeros(Float32, 32, 32), camera, psf_sigma)
        camera isa SCMOSCamera ? map(SMLMBoxer.variance_gaussian_window, (args.sigma_small, args.sigma_large)) :
            size(first(SMLMBoxer.dog_kernel_pair(args.sigma_small, args.sigma_large)), 1)
    end
    ideal(x, y) = IdealCamera(x, y)
    scmos(x, y) = SCMOSCamera(x, y; readnoise=eltype(x)(1.5))

    # Pixel sizes and PSF widths (µm) whose window is a whole number of pixels: 8 PSF widths for an
    # ideal camera, 3 and 6 for sCMOS. The rounding of Float32 edges, which depends on the crop's
    # place on the chip, put the window just above or below it, so crops differed by a pixel or two.
    # For the pairs marked *, so did a Float32 camera at the chip's first pixel and a Float64 one.
    for (make, pixel_size, psf_sigma, expected) in (
            (ideal, 0.08, 0.13, 13), (ideal, 0.08, 0.11, 11), (ideal, 0.1, 0.1375, 11),
            (ideal, 0.12, 0.135, 9), (ideal, 0.1, 0.13, 11),
            (ideal, 0.072, 0.135, 15),  # *
            (scmos, 0.1, 0.1, (3, 6)), (scmos, 0.08, 0.12, (5, 9)), (scmos, 0.1, 0.13, (4, 8)),
            (scmos, 0.12, 0.14, (4, 7)))  # *
        edges = Float32.((0:2048) .* pixel_size)
        sizes = [window_sizes(make(edges[start:(start + 32)], edges[1:33]), psf_sigma) for start in 1:2016]
        @test all(==(expected), sizes)
        exact = collect((0:32) .* pixel_size)
        @test window_sizes(make(exact, exact), psf_sigma) == expected
    end

    # Two crops of one image, a pixel apart: the same two spots are found in both.
    x = Float32.(100 .+ (0:42) .* 0.1)
    y = Float32.((0:40) .* 0.1)
    emitters = [Emitter2DFit{Float64}(x0, 1.95, photons, 0.0, 0.0, 0.0, 0.0, 0.0; frame=1)
        for (x0, photons) in ((101.65, 600.0), (102.35, 3000.0))]
    found = map((2, 3)) do start
        camera = IdealCamera(x[start:(start + 40)], y)
        image, _ = gen_images(BasicSMLD(emitters, camera, 1, 1), GaussianPSF(0.1375);
            threaded=false, sampling=32)
        rois, _ = getboxes(Float32.(image), camera; psf_sigma=0.1375, min_photons=500, backend=:cpu)
        sort(collect(zip(rois.x_corners .+ start, rois.y_corners)))
    end
    @test found[1] == found[2]
end
