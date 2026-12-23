using Test, SMLMBoxer
using SMLMData: SCMOSCamera
using OffsetArrays: OffsetArray

# An array type of the caller's own, like a lazily read file: only size and getindex.
struct LazyImage{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    pixels::A
end
Base.size(image::LazyImage) = size(image.pixels)
Base.getindex(image::LazyImage{T,N}, i::Vararg{Int,N}) where {T,N} = image.pixels[i...]

# Two stacks combined pixel by pixel when read: its parent is not an array.
struct Difference{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    stacks::Tuple{A,A}
end
Base.size(image::Difference) = size(image.stacks[1])
Base.parent(image::Difference) = image.stacks
Base.getindex(image::Difference{T,N}, i::Vararg{Int,N}) where {T,N} =
    image.stacks[1][i...] - image.stacks[2][i...]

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
                Difference((image .+ 7, fill(7f0, size(image)))),
                Difference((UInt16.(image) .+ 0x0007, fill(0x0007, size(image)))),
                OffsetArray(image, -1, -1, -1), OffsetArray(UInt16.(image), 5, 3, 0),
                @view(outer[5:36, 6:45, 1:2:6]), permuted,
                @view(outer[5:36, 6:45, LazyImage([1, 3, 5])]))
            boxes, _ = getboxes(input, cam; kw...)
            @test boxes.data == expected.data
            @test boxes.x_corners == expected.x_corners
            @test boxes.y_corners == expected.y_corners
            @test boxes.frame_indices == expected.frame_indices
        end
    end
    # Nothing is copied for Base's wrappers of an Array.
    @test all(SMLMBoxer.reads_in_place, (image, permuted, @view(outer[5:36, 6:45, 1:2:6])))
    empty_stack = OffsetArray(zeros(Float32, 32, 40, 0), 0:31, 0:39, 0:-1)
    @test isempty(getboxes(empty_stack; kw...)[1].data)
end
