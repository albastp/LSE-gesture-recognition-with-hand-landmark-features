using Random, Statistics, DataFrames, CSV, Printf
using SymDoME
include(joinpath(@__DIR__, "..", "helpers", "solutions2.jl"))
Random.seed!(42)
println("Loading LSE landmark features...")
script_dir = @__DIR__
dataset_path = joinpath(script_dir, "..", "dataset", "landmarks_lse.csv")
if !isfile(dataset_path)
    error("ERROR: dataset CSV not found. Run tools/generate_dataset.py first.")
end
df = CSV.read(dataset_path, DataFrame)
inputs = Matrix(Float64.(df[:, 1:63]))
targets = Vector(df[:, :letra])
classes_present = sort(unique(targets))
valores_nodos = [10, 20, 30, 50, 75, 100, 125, 150]
indices_cv = crossvalidation(targets, 5)
best_acc = -1.0
best_matrix = nothing
println("\n" * "="^65)
println("EXPERIMENTAL RESULTS: DoME")
println("="^65)
@printf("%-20s %-20s %-20s\n", "maximumNodes", "Mean Accuracy", "Std. Dev.")
println("-"^65)
for nodos in valores_nodos
    params = Dict("maximumNodes" => nodos)
    results = modelCrossValidation(:DoME, params, (inputs, targets), indices_cv)
    mean_acc, acc_std = results[1]
    confusion_matrix = results[8]
    @printf("%-20d %-20.4f %-20.4f\n", nodos, mean_acc, acc_std)
    if mean_acc > best_acc
        global best_acc = mean_acc
        global best_matrix = confusion_matrix
    end
end
println("-"^65)
println("\nCONFUSION MATRIX (Best configuration):")
print("      ")
for c in classes_present print(" $(c) ") end
println()
for i in 1:size(best_matrix, 1)
    @printf("%-5s", classes_present[i])
    for j in 1:size(best_matrix, 2)
        @printf("[%2d]", best_matrix[i, j])
    end
    println()
end
println("="^65)
