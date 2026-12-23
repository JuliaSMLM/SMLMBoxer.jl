using Test, SMLMBoxer

@testset "recommend_batch_size rejects settings it cannot use" begin
    @test recommend_batch_size(64, 64; backend=:cpu) >= 1
    for backend in (:CPU, :cuda)
        @test_throws ArgumentError recommend_batch_size(64, 64; backend)
    end
    for memory_fraction in (80, 0, -0.5, NaN)
        @test_throws ArgumentError recommend_batch_size(64, 64; backend=:cpu, memory_fraction)
    end
end

@testset "CPU filtering keeps no filter-sized copy of the image per thread" begin
    # NNlib before 0.9.55 allocated image size x kernel size for every thread: 484 MiB here
    # with one thread and 15 GiB with 32.
    image = zeros(Float32, 1024, 1024)
    image[500, 500] = 1000
    detect() = getboxes(image; sigma_small=1.35, sigma_large=2.7, minval=10.0, backend=:cpu)
    detect()
    @test (@allocated detect()) < 256 * 2^20
end
