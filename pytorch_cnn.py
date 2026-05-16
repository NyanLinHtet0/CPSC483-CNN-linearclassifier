from torch_cnn_lib import CNNConfig, TrainConfig, run_training_experiment


def main():
    output_class = 10
    image_inputsize = (20, 20)
    kernel_shape = (3, 3)
    pool_size = (2, 2)
    stride = (2, 2)

    widths = [32, 64]
    hidden_layerwidths = [128, 64]

    epochs = 400

    # Optimizer choices:
    #   optimizer_name = "sgd"  -> plain SGD if momentum = 0.0
    #   optimizer_name = "sgd"  -> SGD + momentum if momentum > 0.0
    #   optimizer_name = "adam" -> Adam optimizer, momentum is ignored

    optimizer_name = "adam"
    momentum = 0.9
    weight_decay = 0.0

    # For SGD + momentum, 0.005 is fine to start.
    # For Adam, try 0.001 first.
    learning_rate = 0.001
    batch_size = 1024

    run_name = (
        f"widths={widths}_fc={hidden_layerwidths}_"
        f"input{image_inputsize}_ysize={output_class}_"
        f"optimizer={optimizer_name}_momentum={momentum}_"
        f"lr={learning_rate}_batch={batch_size}_epoch={epochs}"
    )

    cnn_config = CNNConfig(
        output_classes=output_class,
        image_inputsize=image_inputsize,
        kernel_shape=kernel_shape,
        pool_size=pool_size,
        stride=stride,
        widths=widths,
        hidden_layerwidths=hidden_layerwidths,
        pad=1,
    )

    train_config = TrainConfig(
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        seed=3,
        use_amp=True,
        num_workers=0,
        optimizer_name=optimizer_name,
        momentum=momentum,
        weight_decay=weight_decay,

        # Optional NumPy bridge:
        # Put your NumPy .npz path here if you want to initialize PyTorch from it.
        # Example:
        # numpy_weight_path="training_runs/trained_parameters_.../run_parameters_..._init.npz",
        #numpy_weight_path="training_runs/trained_parameters_widths=[32, 64]_fc=[128, 64]_input(20, 20)_ysize=10_test_run/run_parameters_widths=[32, 64]_fc=[128, 64]_input(20, 20)_ysize=10_init.npz",

        results_dir="training_runs",
        run_name=run_name,
        save_initial_weights=True,
        save_epoch_weights=True,
        save_final_weights=True,
        save_metrics_json=True,
        load_existing_weights=False,
        plot_results=True,
    )

    run_training_experiment(
        cnn_config=cnn_config,
        train_config=train_config,
        data_root=".",
        weight_root=".",
    )


if __name__ == "__main__":
    main()
