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
kernels = ["linear", "rbf", "poly"]
valores_C = [0.1, 1.0, 10.0, 100.0]
configuraciones = [
    ("linear",1.0),
    ("linear",10.0),
    ("linear",100.0),
    ("rbf",1.0),
    ("rbf",10.0),
    ("rbf",100.0),
    ("sigmoid",1.0),
    ("sigmoid",10.0),
    ("sigmoid",100.0),
]
indices_cv = crossvalidation(targets, 5)
best_acc = -1.0
best_matrix = nothing
best_config = ("", 0.0)
println("\n" * "="^65)
println("EXPERIMENTAL RESULTS: SVM")
println("="^65)
@printf("%-12s %-10s %-20s %-20s\n", "Kernel", "C", "Mean Accuracy", "Std. Dev.")
println("-"^65)
for (kernel, C) in configuraciones
    params = Dict{String, Any}(
        "kernel" => kernel,
        "C" => C,
        "gamma" => 1/63,
        "coef0" => 0
    )
    results = modelCrossValidation(:SVC, params, (inputs, targets), indices_cv)
    mean_acc, acc_std = results[1]
    confusion_matrix = results[8]
    @printf("%-12s %-10.1f %-20.4f %-20.4f\n", kernel, C, mean_acc, acc_std)
    if mean_acc > best_acc
        global best_acc = mean_acc
        global best_matrix = confusion_matrix
        global best_config = (kernel, C)
    end
end
println("-"^65)
@printf("Best configuration: kernel=%-8s C=%.1f   Accuracy=%.4f\n",
        best_config[1], best_config[2], best_acc)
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
