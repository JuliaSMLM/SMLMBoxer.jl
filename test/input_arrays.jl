using Test, SMLMBoxer
using SMLMData: SCMOSCamera

# An array type of the caller's own, like a lazily read file: only size and getindex.
struct LazyImage{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    pixels::A
end
Base.size(image::LazyImage) = size(image.pixels)
Base.getindex(image::LazyImage{T,N}, i::Vararg{Int,N}) where {T,N} = image.pixels[i...]

@testset "Any AbstractArray gives the boxes of the same Array" begin
    image = zeros(Float32, 32, 40, 3)
    for f in axes(image, 3)
        image[8 + f, 20 + 2f, f] = 500
        image[25, 5f, f] = 300
    end
    outer = zeros(Float32, 40, 50, 6)
    outer[5:36, 6:45, 1:2:6] .= image
    permuted = PermutedDimsArray(permutedims(image, (2, 1, 3)), (2, 1, 3))
    camera = SCMOSCamera(40, 32, 0.1f0, 1.5f0; offset=0f0, gain=1f0, qe=1f0)
    kw = (minval=5.0, backend=:cpu)
    for cam in (nothing, camera)
        expected, _ = getboxes(image, cam; kw...)
        @test length(expected) == 6
        for input in (LazyImage(image), LazyImage(Float64.(image)), LazyImage(UInt16.(image)),
                @view(outer[5:36, 6:45, 1:2:6]), permuted)
            boxes, _ = getboxes(input, cam; kw...)
            @test boxes.data == expected.data
            @test boxes.x_corners == expected.x_corners
            @test boxes.y_corners == expected.y_corners
            @test boxes.frame_indices == expected.frame_indices
        end
    end
    @test SMLMBoxer.readable_image(image) === image
    @test SMLMBoxer.readable_image(permuted) === permuted  # no copy of a large host stack
end
