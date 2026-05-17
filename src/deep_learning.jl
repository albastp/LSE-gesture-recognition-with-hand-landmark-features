using Flux
using Flux.Losses
using Flux: onehotbatch, onecold, adjust!
using JLD2, FileIO
using Statistics: mean
using ImageTransformations
using Random
include(joinpath(@__DIR__, "..", "helpers", "solutions.jl"))
function printConfusionMatrix(outputs::AbstractArray{Bool,2}, targets::AbstractArray{Bool,2})
    numClasses = size(targets, 2)
    conf_matrix = zeros(Int, numClasses, numClasses)
    for i in 1:size(targets, 1)
        out_idx = findfirst(outputs[i, :])
        tgt_idx = findfirst(targets[i, :])
        if !isnothing(out_idx) && !isnothing(tgt_idx)
            conf_matrix[tgt_idx, out_idx] += 1
        end
    end
    println("--------------------------------------------------")
    println("Confusion matrix (Rows: Actual, Columns: Predicted):")
    display(conf_matrix)
    println("--------------------------------------------------")
end
function get_cv_indices(num_patterns, num_folds, current_fold, random_indices)
    fold_size = div(num_patterns, num_folds)
    test_start = (current_fold - 1) * fold_size + 1
    test_end = current_fold == num_folds ? num_patterns : current_fold * fold_size
    test_indices = random_indices[test_start:test_end]
    train_indices = setdiff(random_indices, test_indices)
    return train_indices, test_indices
end
println("Loading MNIST data...")
train_images_mnist   = JLD2.load("MNIST.jld2", "train_imgs");
train_labels_mnist = JLD2.load("MNIST.jld2", "train_labels");
test_images_mnist    = JLD2.load("MNIST.jld2", "test_imgs");
test_labels_mnist  = JLD2.load("MNIST.jld2", "test_labels");
all_images  = vcat(train_images_mnist, test_images_mnist)[1:1000]
all_labels = vcat(train_labels_mnist, test_labels_mnist)[1:1000]
labels = 0:9
total_patterns = length(all_images)
global_random_indices = randperm(total_patterns)
println("Data loaded successfully. Total images: ", total_patterns)
function convert_image_array_whcn(images)
    num_patterns = length(images);
    new_array = Array{Float32,4}(undef, 28, 28, 1, num_patterns);
    for i in 1:num_patterns
        resized_image = imresize(images[i], (28, 28))
        new_array[:,:,1,i] .= resized_image[:,:]';
    end;
    return new_array;
end;
activation_function = relu;
function create_neural_network(architecture_id)
    if architecture_id == 1
        return Chain(
            Conv((3, 3), 1=>16, pad=(1,1), activation_function), MaxPool((2,2)),
            Conv((3, 3), 16=>32, pad=(1,1), activation_function), MaxPool((2,2)),
            Conv((3, 3), 32=>32, pad=(1,1), activation_function), MaxPool((2,2)),
            x -> reshape(x, :, size(x, 4)),
            Dense(288, length(labels)),
            softmax
        )
    elseif architecture_id == 2
        return Chain(
            Conv((3, 3), 1=>16, pad=(1,1), activation_function), MaxPool((2,2)),
            Conv((3, 3), 16=>32, pad=(1,1), activation_function), MaxPool((2,2)),
            x -> reshape(x, :, size(x, 4)),
            Dense(7*7*32, length(labels)),
            softmax
        )
    elseif architecture_id == 3
        return Chain(
            Conv((3, 3), 1=>32, pad=(1,1), activation_function), MaxPool((2,2)),
            Conv((3, 3), 32=>64, pad=(1,1), activation_function), MaxPool((2,2)),
            x -> reshape(x, :, size(x, 4)),
            Dense(7*7*64, length(labels)),
            softmax
        )
    elseif architecture_id == 4
        return Chain(
            Conv((5, 5), 1=>16, pad=(2,2), activation_function), MaxPool((2,2)),
            x -> reshape(x, :, size(x, 4)),
            Dense(14*14*16, length(labels)),
            softmax
        )
    end
end
for current_architecture in 1:4
    println("\n\n==================================================")
    println("EVALUATING ARCHITECTURE ", current_architecture)
    println("==================================================")
    for fold in 1:5
        println("\n --- FOLD ", fold, " ---")
        idx_train, idx_test = get_cv_indices(total_patterns, 5, fold, global_random_indices)
        train_imgs   = all_images[idx_train]
        train_labels = all_labels[idx_train]
        test_imgs    = all_images[idx_test]
        test_labels  = all_labels[idx_test]
        train_imgs_whcn = convert_image_array_whcn(train_imgs);
        test_imgs_whcn  = convert_image_array_whcn(test_imgs);
        train_set = [ (train_imgs_whcn, oneHotEncoding(train_labels, labels)') ];
        test_set = (test_imgs_whcn, oneHotEncoding(test_labels, labels)');
        train_imgs_whcn = nothing;
        test_imgs_whcn = nothing;
        GC.gc();
        ann = create_neural_network(current_architecture)
        @assert(size(train_set[1][2],1)>2, "Neural network architecture invalid for 2 classes")
        L1 = 0;
        L2 = 0;
        loss(ann, x, y) = (size(y,1) == 1) ? Losses.binarycrossentropy(ann(x),y) : Losses.crossentropy(ann(x),y)
        accuracy_batch(batch) = accuracy(ann(batch[1])', batch[2]');
        println("Epoch 0: Training accuracy: ", 100*mean(accuracy_batch.(train_set)), " %");
        eta = 0.01;
        opt_state = Flux.setup(Adam(eta), ann);
        println("Starting training...")
        best_accuracy = -Inf;
        stop_criterion = false;
        numEpoch = 0;
        epoch_last_improvement = 0;
        best_model = nothing;
        while !stop_criterion
            Flux.train!(loss, ann, train_set, opt_state);
            numEpoch += 1;
            training_accuracy = mean(accuracy_batch.(train_set));
            if (training_accuracy > best_accuracy)
                best_accuracy = training_accuracy;
                best_model = deepcopy(ann);
                epoch_last_improvement = numEpoch;
            end
            if (numEpoch - epoch_last_improvement >= 5) && (eta > 1e-6)
                eta /= 10.0
                println("   No improvement in 5 epochs, reducing learning rate to ", eta);
                adjust!(opt_state, eta)
                epoch_last_improvement = numEpoch;
            end
            if (training_accuracy >= 0.999)
                println("   Stop: Training accuracy reached 99.9% at epoch $epoch")
                stop_criterion = true;
            end
            if (numEpoch - epoch_last_improvement >= 10)
                println("   Stop: 10 epochs without improvement at epoch $epoch")
                stop_criterion = true;
            end
            println("Epoch ", epoch, ": Training accuracy: ", 100*training_accuracy, " %");
        end
        println("Final results for fold $fold on test set:")
        printConfusionMatrix(classifyOutputs(best_model(test_set[1])'), test_set[2]');
    end
end
