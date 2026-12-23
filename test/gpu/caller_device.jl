using Test, SMLMBoxer, CUDA

# getboxes chooses its GPU by free memory; that choice must stay inside the call. The choice is
# forced here to be another GPU than the caller's. With one visible GPU nothing can switch, and
# the test only checks that the calls work.
@testset "The caller's GPU stays active" begin
    length(CUDA.devices()) > 1 ||
        @info "One visible GPU: the caller's GPU is not tested against a switch"
    # The forced choice must not reach the rest of the suite.
    script = raw"""
    using SMLMBoxer, CUDA

    const chosen = Ref(0)
    @eval SMLMBoxer poll_gpu_nvml(required::Integer; kwargs...) = (true, $(chosen)[])
    active() = Int(CUDA.deviceid(CUDA.device()))
    image = zeros(Float32, 64, 64, 4)
    image[20, 20, :] .= 100
    detect(input) = getboxes(input; minval=1.0, backend=:gpu, gpu_timeout=60.0)
    ran_on(input) = ((boxes, info) = detect(input); length(boxes) == 4 ? info.device_id : -1)

    # A task that has not used CUDA before, and one started after it, stay on the default GPU.
    last_gpu = length(CUDA.devices()) - 1
    chosen[] = last_gpu
    ran, after = fetch(Threads.@spawn (ran_on(image), active()))
    println("fresh|ran=", ran == last_gpu, "|same=", after == 0,
        "|new=", fetch(Threads.@spawn active()) == 0)

    for caller in 0:last_gpu
        chosen[] = last_gpu - caller
        CUDA.device!(caller)
        mine = CUDA.ones(Float32, 8)
        switched = ran_on(image) == chosen[]
        same = active() == caller
        usable = Array(mine .+ CUDA.ones(Float32, 8)) == fill(2f0, 8)
        # An image on a GPU that is not the active one, whole and as a view.
        CUDA.device!(chosen[])
        there = CuArray(image)
        CUDA.device!(caller)
        inputs = (there, @view(there[:, :, 1:4]), @view(there[1:63, 1:63, 1:4]))
        others = all(input -> ran_on(input) == chosen[], inputs) && active() == caller
        println("used|ran=", switched, "|same=", same, "|usable=", usable, "|others=", others)
    end
    """
    cmd = `$(Base.julia_cmd()) --startup-file=no
           --project=$(Base.active_project()) -e $script`
    depot_path = join(DEPOT_PATH, Sys.iswindows() ? ';' : ':')
    cmd = addenv(cmd, "JULIA_DEPOT_PATH" => depot_path)
    output = IOBuffer()
    process = run(pipeline(ignorestatus(cmd); stdout=output))
    @test success(process)
    lines = split(String(take!(output)), '\n'; keepempty=false)
    @test first(lines, 1) == ["fresh|ran=true|same=true|new=true"]
    @test lines[2:end] ==
        fill("used|ran=true|same=true|usable=true|others=true", length(CUDA.devices()))
end
