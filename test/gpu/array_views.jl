using Test, SMLMBoxer, CUDA

@testset "Cropped and permuted views of a CuArray" begin
    outer = zeros(Float32, 64, 72, 8)
    for f in axes(outer, 3)
        outer[20 + f, 30 + 2f, f] = 500
        outer[45, 10 + 4f, f] = 300
    end
    crop = (11:58, 9:64, 1:2:8)
    image = outer[crop...]
    expected, _ = getboxes(image; minval=5.0, backend=:cpu)
    @test length(expected) == 8
    on_gpu = CuArray(outer)
    views = (@view(on_gpu[crop...]), @view(CuArray(UInt16.(outer))[crop...]),
        PermutedDimsArray(CuArray(permutedims(image, (2, 1, 3))), (2, 1, 3)))
    for input in views, backend in (:cpu, :gpu, :auto)
        boxes, info = getboxes(input; minval=5.0, backend, auto_timeout=60.0, gpu_timeout=60.0)
        @test info.backend == (backend == :cpu ? :cpu : :gpu)
        @test boxes.data == expected.data
        @test boxes.x_corners == expected.x_corners
        @test boxes.y_corners == expected.y_corners
        @test boxes.frame_indices == expected.frame_indices
    end
    @test Array(on_gpu) == outer

    # The copy of a view leaves no memory behind in CUDA's pool.
    large = CUDA.zeros(Float32, 256, 256, 800)
    getboxes(@view(large[2:255, 2:255, 1:8]); minval=5.0, backend=:cpu)
    CUDA.reclaim()
    before = CUDA.cached_memory()
    getboxes(@view(large[2:255, 2:255, :]); minval=5.0, backend=:cpu)
    @test CUDA.cached_memory() - before < 32 * 2^20
    CUDA.unsafe_free!(large)
end
