using Random, Statistics, DataFrames, CSV, Printf
include(joinpath(@__DIR__, "..", "helpers", "solutions2.jl"))
Random.seed!(42)
println("Loading LSE landmark features...")
script_dir = @__DIR__
dataset_path = joinpath(script_dir, "..", "dataset", "landmarks_lse.csv")
if !isfile(dataset_path)
    error("ERROR: dataset CSV not found. Verify the dataset folder exists.")
end
df = CSV.read(dataset_path, DataFrame)
inputs = Matrix(df[:, 1:63])
inputs = Float64.(inputs)
targets = Vector(df[:, :letra])
classes_present = sort(unique(targets))
valores_k = [1, 3, 5, 7, 9, 11, 15]
indices_cv = crossvalidation(targets, 5)
best_acc = -1.0
best_matrix = nothing
best_k = -1
println("\n" * "="^65)
println("EXPERIMENTAL RESULTS: k-NEAREST NEIGHBORS (kNN)")
println("="^65)
@printf("%-15s %-20s %-20s\n", "Valor de k", "Mean Accuracy", "Std. Dev.")
println("-"^65)
for k in valores_k
    params = Dict("n_neighbors" => k)
    try
        results = modelCrossValidation(:KNeighborsClassifier, params, (inputs, targets), indices_cv)
        mean_acc, acc_std = results[1]
        confusion_matrix = results[8]
        @printf("%-15d %-20.4f %-20.4f\n", k, mean_acc, acc_std)
        if mean_acc > best_acc
            global best_acc = mean_acc
            global best_matrix = confusion_matrix
            global best_k = k
        end
    catch e
        println("ERROR con k=$k: $(e)")
    end
end
println("-"^65)
if !isnothing(best_matrix)
    println("\nCONFUSION MATRIX (Best configuration: k=$(best_k)):")
    print("     ")
    for c in classes_present
        @printf("  %s ", c)
    end
    println()
    for i in 1:size(best_matrix, 1)
        @printf("%-4s ", classes_present[i])
        for j in 1:size(best_matrix, 2)
            @printf("[%2d]", round(Int, best_matrix[i, j]))
        end
        println()
    end
end
println("="^65)
