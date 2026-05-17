using Random, Statistics, DataFrames, CSV, Printf
include(joinpath(@__DIR__, "..", "helpers", "solutions2.jl"))
Random.seed!(42)
println("Loading LSE landmark features...")
script_dir = @__DIR__
dataset_path = joinpath(script_dir, "..", "dataset", "landmarks_lse.csv")
if !isfile(dataset_path)
    error("ERROR: dataset CSV not found. Run tools/generate_dataset.py first.")
end
df = CSV.read(dataset_path, DataFrame)
inputs = Matrix(df[:, 1:63])
inputs = Float32.(inputs)
targets = Vector(df[:, :letra])
classes_present = sort(unique(targets))
architectures = [
    (topology = [32], learningRate = 0.01, maxEpochs = 100, numExecutions = 10),
    (topology = [64], learningRate = 0.01, maxEpochs = 100, numExecutions = 10),
    (topology = [128], learningRate = 0.01, maxEpochs = 100, numExecutions = 10),
    (topology = [256], learningRate = 0.005, maxEpochs = 100, numExecutions = 10),
    (topology = [64, 32], learningRate = 0.01, maxEpochs = 100, numExecutions = 10),
    (topology = [128, 64], learningRate = 0.005, maxEpochs = 100, numExecutions = 10),
    (topology = [256, 128], learningRate = 0.005, maxEpochs = 100, numExecutions = 10),
    (topology = [96, 48], learningRate = 0.01, maxEpochs = 100, numExecutions = 10),
]
indices_cv = crossvalidation(targets, 5)
best_acc = -1.0
best_matrix = nothing
best_architecture = nothing
println("\n" * "="^80)
println("EXPERIMENTAL RESULTS: ARTIFICIAL NEURAL NETWORKS")
println("="^80)
@printf("%-30s %-20s %-20s\n", "Architecture", "Mean Accuracy", "Std. Dev.")
println("-"^80)
for (idx, arch) in enumerate(architectures)
    capas_str = join(arch.topology, "-")
    arch_desc = "$capas_str | LR: $(arch.learningRate) | Epochs: $(arch.maxEpochs)"
    try
        params = Dict(
            "topology" => arch.topology,
            "learningRate" => arch.learningRate,
            "maxEpochs" => arch.maxEpochs,
            "numExecutions" => arch.numExecutions,
            "validationRatio" => 0.2
        )
        results = modelCrossValidation(:ANN, params, (inputs, targets), indices_cv)
        mean_acc, acc_std = results[1]
        confusion_matrix = results[8]
        @printf("%-30s %-20.4f %-20.4f\n", arch_desc, mean_acc, acc_std)
        if mean_acc > best_acc
            global best_acc = mean_acc
            global best_matrix = confusion_matrix
            global best_architecture = arch_desc
        end
    catch e
        println("ERROR in architecture $arch_desc: $(e)")
        @printf("%-30s %-20s %-20s\n", arch_desc, "ERROR", "N/A")
    end
end
println("-"^80)
println("\n" * "="^80)
println("BEST CONFIGURATION: $best_architecture")
println("MAX ACCURACY: $(best_acc)")
println("="^80)
if !isnothing(best_matrix)
    println("\nCONFUSION MATRIX (Best configuration):")
    print("      ")
    for c in classes_present print(" $(c) ") end
    println()
    for i in 1:size(best_matrix, 1)
        @printf("%-5s", classes_present[i])
        for j in 1:size(best_matrix, 2)
            @printf("[%2d]", round(Int, best_matrix[i, j]))
        end
        println()
    end
end
println("="^80)
