using Test, SMLMBoxer, SMLMData, Random

const REPO = pkgdir(SMLMBoxer)

@testset "Documentation" begin
    # A copied call without a camera gives boxes with 1 µm pixels and no calibration.
    pages = [read(joinpath(REPO, path), String) for path in
        ("README.md", "api_overview.md", "docs/src/index.md", "docs/src/examples.md")]
    push!(pages, string(@doc getboxes))
    for page in pages
        calls = [m.match for m in eachmatch(r"getboxes\(\w+[;,][^\n]*", page)]
        @test !isempty(calls)
        @test all(call -> occursin(r"^getboxes\(\w+, *camera", call), calls)
    end

    # The examples page, run from top to bottom on the CPU, without the parts that need a GPU, files
    # or a stack of 1,000 frames.
    page = read(joinpath(REPO, "docs/src/examples.md"), String)
    blocks = [m[1] for m in eachmatch(r"```julia\n(.*?)\n```"s, page)]
    filter!(b -> !occursin(r"using CUDA|load_image_stack|large_stack", b), blocks)
    tutorial = Module(:Tutorial)
    value(name) = Core.eval(tutorial, name)
    set(name, x) = Core.eval(tutorial, Expr(:(=), name, x))
    run_block(b) = redirect_stdout(() -> include_string(tutorial, b), devnull)
    Core.eval(tutorial, :(import SMLMBoxer))
    Core.eval(tutorial, :(getboxes(args...; kw...) = SMLMBoxer.getboxes(args...; kw..., backend=:cpu)))
    Random.seed!(31)
    for block in blocks
        if occursin("min_intensity", block)
            # The intensity filter keeps the page's own spots, which are equally bright, and must drop
            # a box that holds only the camera's offset.
            batch = value(:roi_batch)
            run_block(block)
            @test length(value(:keep)) >= 0.95 * length(batch) > 90
            dark = fill(100f0, batch.roi_size, batch.roi_size)
            spot = copy(dark)
            spot[4:6, 4:6] .+= 50
            set(:roi_batch, ROIBatch(cat(spot, dark; dims=3), Int32[1, 1], Int32[1, 1], Int32[1, 1], batch.camera))
            run_block(block)
            @test value(:keep) == [1]
            set(:roi_batch, batch)
        elseif occursin("detections_per_frame", block)
            # The middle frame holds the camera's offset and no spot.
            stack = value(:imagestack)
            set(:imagestack, cat(stack, fill!(similar(stack), 100), stack; dims=3))
            run_block(block)
            counts = value(:detections_per_frame)
            @test length(counts) == 3
            @test counts[2] == 0 && counts[1] == counts[3] > 0
        else
            run_block(block)
        end
        # Whatever was detected last still carries the camera of its image.
        occursin("getboxes(", block) && @test value(:roi_batch).camera === value(:camera)
    end
    # 90 emitters found and 10 boxes in an empty corner are not 100 of 100.
    @test (value(:found), value(:false_boxes)) == (100, 0)
    corners = [Int32[1 + 20i for i in 1:10 for _ in 1:10] Int32[1 + 20j for _ in 1:10 for j in 1:10]] .+ Int32(5)
    corners[91:100, :] .= 1
    partly = ROIBatch(zeros(Float32, 11, 11, 100), corners[:, 1], corners[:, 2], ones(Int32, 100), value(:camera))
    @test Core.eval(tutorial, :(match_boxes($partly, emitters, pixel_size))) == (90, 10)
end
