using Test, SMLMBoxer, CUDA

# getboxes picks the GPU with the most free memory; that choice must stay inside the call.
# Needs two visible GPUs: with one there is nothing to switch.
@testset "The caller's GPU stays active" begin
    image = zeros(Float32, 64, 64, 4)
    image[20, 20, :] .= 100
    original = CUDA.deviceid(CUDA.device())
    try
        for caller in 0:length(CUDA.devices())-1
            CUDA.device!(caller)
            mine = CUDA.ones(Float32, 8)
            for other in 0:length(CUDA.devices())-1
                @test SMLMBoxer.on_device(() -> CUDA.deviceid(CUDA.device()), other) == other
                @test CUDA.deviceid(CUDA.device()) == caller
            end
            held = CUDA.zeros(UInt8, 2 * 1024^3)  # so that another GPU, if equally idle, is chosen
            boxes, info = getboxes(image; minval=1.0, backend=:gpu, gpu_timeout=60.0)
            @test length(boxes) == 4 && info.backend == :gpu
            @test CUDA.deviceid(CUDA.device()) == caller
            @test Array(mine .+ CUDA.ones(Float32, 8)) == fill(2f0, 8)
            CUDA.device!(caller)
            CUDA.unsafe_free!(held)
            CUDA.reclaim()
        end
    finally
        CUDA.device!(original)
        CUDA.reclaim()
    end
end
