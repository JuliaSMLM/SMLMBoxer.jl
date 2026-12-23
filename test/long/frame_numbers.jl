using Test, SMLMBoxer

@testset "Frame numbers above 2^24 are exact" begin
    frames = 2^24 .+ [1, 3, 6]
    image = zeros(Float32, 3, 3, last(frames))
    image[2, 2, frames] .= 1000
    boxes, _ = getboxes(image; boxsize=3, minval=10.0, backend=:cpu)
    @test boxes.frame_indices == frames
    @test all(==(1000), boxes.data[2, 2, :])
end
