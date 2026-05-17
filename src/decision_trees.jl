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
targets = Vector(df[:, :letra])
classes_present = sort(unique(targets))
depths = [2, 4, 8, 12, 16, 20]
indices_cv = crossvalidation(targets, 5)
best_acc = -1.0
best_matrix = nothing
println("\n" * "="^65)
println("EXPERIMENTAL RESULTS: DECISION TREES")
println("="^65)
@printf("%-15s %-20s %-20s\n", "Depth", "Mean Accuracy", "Std. Dev.")
println("-"^65)
for d in depths
    params = Dict("max_depth" => d)
    results = modelCrossValidation(:DecisionTreeClassifier, params, (inputs, targets), indices_cv)
    mean_acc, acc_std = results[1]
    confusion_matrix = results[8]
    @printf("%-15d %-20.4f %-20.4f\n", d, mean_acc, acc_std)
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
