import click

import fennomix_mhc


@click.group(
    context_settings=dict(help_option_names=["-h", "--help"]),
    invoke_without_command=True,
    help="Pretrained model to embed molecules and peptides for MHC class I binding prediction",
)
@click.pass_context
@click.version_option(fennomix_mhc.__version__, "-v", "--version")
def run(ctx, **kwargs):
    click.echo(
        rf"""
            _____                 ___            _
           |  ___|__ _ __  _ __  / _ \ _ __ ___ (_)_  __
           | |_ / _ \ '_ \| '_ \| | | | '_ ` _ \| \ \/ /
           |  _|  __/ | | | | | | |_| | | | | | | |>  <
           |_|  \___|_| |_|_| |_|\___/|_| |_| |_|_/_/\_\
        ...................................................
        .{fennomix_mhc.__version__.center(50)}.
        .{fennomix_mhc.__github__.center(50)}.
        .{fennomix_mhc.__license__.center(50)}.
        ...................................................
        """
    )
    if ctx.invoked_subcommand is None:
        click.echo(run.get_help(ctx))


@run.command(
    "check",
    help="Check if this package works, and download the model files if missing.",
)
def check():
    import fennomix_mhc.pipeline_api as pipeline_api

    pipeline_api.PretrainedModels(device="cpu")


@run.command(
    "download-models",
    help="Fetch/check four pinned release assets. Candidate release is not yet published.",
)
@click.option(
    "--model-dir", type=click.Path(), default=None, help="Model cache directory."
)
@click.option(
    "--model-version",
    default=None,
    help="Fixed release tag, e.g. v0.1.0-rc1; never latest.",
)
@click.option(
    "--base-url",
    default=None,
    help="Optional trusted HTTPS mirror; pinned SHA256 still enforced.",
)
@click.option(
    "--offline",
    is_flag=True,
    default=None,
    help="Validate local cache without downloading.",
)
def download_models(model_dir, model_version, base_url, offline):
    from fennomix_mhc.model_assets import download_release_models

    for name, path in download_release_models(
        model_dir, model_version, base_url, offline
    ).items():
        click.echo(f"Verified {name}: {path}")


@run.command(
    "embed-proteins", help="Embed MHC class I proteins using FennOmix-MHC MHC encoder"
)
@click.option(
    "--fasta",
    type=click.Path(exists=True),
    required=True,
    help="Path to fasta file containing MHC class I protein sequences. "
    "    Format: >A01_01\nSEQUENCE",
)
@click.option(
    "--out-folder",
    type=click.Path(),
    required=True,
    help="Folder path to save mhc_embeddings.pkl.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default="cuda",
    show_default=True,
    help="Device to use. Options: 'cpu', 'cuda' (for NVIDIA GPUs), or 'mps' (for Apple Silicon GPUs).",
)
def embed_proteins(fasta, out_folder, device):
    import fennomix_mhc.pipeline_api as pipeline_api

    pipeline_api.embed_proteins(fasta, out_folder, device)


@run.command(
    "embed-peptides",
    help="Embed peptides that non-specifically digested from fasta/tsv using FennOmix-MHC peptide encoder",
)
@click.option(
    "--peptide-file",
    type=click.Path(exists=True),
    required=True,
    help="Path to fasta/tsv file containing peptides.",
)
@click.option(
    "--out-folder",
    type=click.Path(),
    required=True,
    help="Folder path to save peptide_embeddings.pkl.",
)
@click.option(
    "--min-peptide-length",
    type=int,
    default=8,
    show_default=True,
    help="Minimum peptide length.",
)
@click.option(
    "--max-peptide-length",
    type=int,
    default=14,
    show_default=True,
    help="Maximum peptide length.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default="cuda",
    show_default=True,
    help="Device to use. Options: 'cpu', 'cuda' (for NVIDIA GPUs), or 'mps' (for Apple Silicon GPUs).",
)
@click.option(
    "--use-pseudo",
    default=False,
    required=False,
    help="If use pseudo (netMHCpan) sequences for MHC embedding.",
)
def embed_peptides(
    peptide_file,
    out_folder,
    min_peptide_length,
    max_peptide_length,
    device,
    use_pseudo,
):
    import fennomix_mhc.pipeline_api as pipeline_api

    pipeline_api.embed_peptides_from_file(
        peptide_file,
        out_folder,
        min_peptide_length,
        max_peptide_length,
        device=device,
        use_pseudo=use_pseudo,
    )


@run.command(
    "predict-epitopes-for-mhc",
    help="Predict peptide binders to MHC class I molecules",
)
@click.option(
    "--peptide-file",
    type=click.Path(exists=True),
    required=True,
    help="Path to tsv file containing peptides or fasta file for non-specific digestion.",
)
@click.option(
    "--alleles",
    type=str,
    required=True,
    help="List of MHC class I alleles, separated by commas. Example: A01_01,B07_02,C07_02.",
)
@click.option(
    "--out-folder",
    type=click.Path(),
    required=True,
    help="Output folder for the results.",
)
@click.option(
    "--out-fasta-format", is_flag=True, help="If output the results in fasta format."
)
@click.option(
    "--min-peptide-length",
    type=int,
    default=8,
    show_default=True,
    help="Minimum peptide length.",
)
@click.option(
    "--max-peptide-length",
    type=int,
    default=14,
    show_default=True,
    help="Maximum peptide length.",
)
@click.option(
    "--outlier-distance",
    type=float,
    default=0.4,
    show_default=True,
    help="Filter peptide by best allele binding distance.",
)
@click.option(
    "--hla-file",
    default=None,
    required=False,
    help="Path to the fasta file or pre-computed MHC protein embeddings file (.pkl) or fasta file. "
    "If None, a default embedding .pkl file will be used. "
    "If your desired alleles are not included in the default file",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default="cuda",
    show_default=True,
    help="Device to use. Options: 'cpu', 'cuda' (for NVIDIA GPUs), or 'mps' (for Apple Silicon GPUs).",
)
@click.option(
    "--use-pseudo",
    default=False,
    required=False,
    help="If use pseudo (netMHCpan) sequences for MHC embedding.",
)
def predict_epitopes_for_mhc(
    peptide_file,
    alleles,
    out_folder,
    out_fasta_format,
    min_peptide_length,
    max_peptide_length,
    outlier_distance,
    hla_file,
    device,
    use_pseudo,
):
    import fennomix_mhc.pipeline_api as pipeline_api

    alleles = [x.strip() for x in alleles.split(",")]
    pipeline_api.predict_epitopes_for_mhc(
        peptide_file,
        alleles,
        out_folder,
        out_fasta_format,
        min_peptide_length,
        max_peptide_length,
        outlier_distance,
        hla_file,
        device=device,
        use_pseudo=use_pseudo,
    )


@run.command(
    "predict-mhc-binders-for-epitopes",
    help="Predict binding MHC class I molecules to the given epitopes",
)
@click.option(
    "--peptide-file",
    type=click.Path(exists=True),
    help="Path to tsv file containing peptides or fasta file for non-specific digestion.",
)
@click.option(
    "--out-folder",
    type=click.Path(),
    required=True,
    help="Output folder for the results.",
)
@click.option(
    "--min-peptide-length",
    type=int,
    default=8,
    show_default=True,
    help="Minimum peptide length.",
)
@click.option(
    "--max-peptide-length",
    type=int,
    default=14,
    show_default=True,
    help="Maximum peptide length.",
)
@click.option(
    "--outlier-distance",
    type=float,
    default=0.4,
    show_default=True,
    help="Filter outliers by binding distance.",
)
@click.option(
    "--hla-file",
    default=None,
    help="Path to the pre-computed MHC protein embeddings file (.pkl). "
    "If None, a default embedding file will be used. "
    "If your desired alleles are not included in the default file, "
    "you can generate a custom embedding file using the *embed_proteins* command.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default="cuda",
    show_default=True,
    help="Device to use. Options: 'cpu', 'cuda' (for NVIDIA GPUs), or 'mps' (for Apple Silicon GPUs).",
)
@click.option(
    "--use-pseudo",
    default=False,
    required=False,
    help="If use pseudo (netMHCpan) sequences for MHC embedding.",
)
def predict_mhc_binders_for_epitopes(
    peptide_file,
    out_folder,
    min_peptide_length,
    max_peptide_length,
    outlier_distance,
    hla_file,
    device,
    use_pseudo,
):
    import fennomix_mhc.pipeline_api as pipeline_api

    pipeline_api.predict_mhc_binders_for_epitopes(
        peptide_file,
        out_folder,
        min_peptide_length,
        max_peptide_length,
        outlier_distance,
        hla_file,
        device=device,
        use_pseudo=use_pseudo,
    )


@run.command(
    "deconvolute-peptides",
    help="De-convolute peptides into clusters.",
)
@click.option(
    "--peptide-file",
    type=click.Path(exists=True),
    help="Path to fasta/peptide_tsv or peptide pre-embedding file (.pkl).",
)
@click.option(
    "--n-centroids",
    type=int,
    default=8,
    show_default=True,
    help="Number of kmeans centroids to cluster. It's better to add 1-2 to "
    "the number you expect, otherwise; some outliers may affect the clustering.",
)
@click.option(
    "--out-folder",
    type=click.Path(),
    required=True,
    help="Output folder for the results.",
)
@click.option(
    "--min-peptide-length",
    type=int,
    default=8,
    show_default=True,
    help="Minimum peptide length.",
)
@click.option(
    "--max-peptide-length",
    type=int,
    default=12,
    show_default=True,
    help="Maximum peptide length.",
)
@click.option(
    "--hla-file",
    default=None,
    required=False,
    help="Path to the fasta file or pre-computed MHC protein embeddings file (.pkl) or fasta file. "
    "If None, a default embedding pkl file will be used. "
    "If your desired alleles are not included in the default file, ",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default="cuda",
    show_default=True,
    help="Device to use. Options: 'cpu', 'cuda' (for NVIDIA GPUs), or 'mps' (for Apple Silicon GPUs).",
)
@click.option(
    "--use-pseudo",
    default=False,
    required=False,
    help="If use pseudo (netMHCpan) sequences for MHC embedding.",
)
def deconvolute_peptides(
    peptide_file,
    n_centroids,
    out_folder,
    min_peptide_length,
    max_peptide_length,
    hla_file,
    device,
    use_pseudo,
):
    import fennomix_mhc.pipeline_api as pipeline_api

    pipeline_api.deconvolute_peptides(
        peptide_file,
        n_centroids,
        out_folder,
        min_peptide_length=min_peptide_length,
        max_peptide_length=max_peptide_length,
        outlier_distance=100,  # no distance refinement
        hla_file_path=hla_file,
        device=device,
        use_pseudo=use_pseudo,
    )


@run.command(
    "deconvolute-and-predict-peptides",
    help="De-convolute peptides into clusters, and then predict a peptide library based on the cluster.",
)
@click.option(
    "--peptide-file-to-deconv",
    type=click.Path(exists=True),
    help="Path to fasta/peptide_tsv or peptide pre-embedding file (.pkl).",
)
@click.option(
    "--peptide-file-to-predict",
    type=click.Path(exists=True),
    help="Path to fasta/peptide_tsv or peptide pre-embedding file (.pkl).",
)
@click.option(
    "--n-centroids",
    type=int,
    default=8,
    show_default=True,
    help="Number of kmeans centroids to cluster. It's better to add 1-2 to "
    "the number you expect, otherwise; some outliers may affect the clustering.",
)
@click.option(
    "--out-folder",
    type=click.Path(),
    required=True,
    help="Output folder for the results.",
)
@click.option(
    "--out-fasta-format", is_flag=True, help="If output the results in fasta format."
)
@click.option(
    "--min-peptide-length",
    type=int,
    default=8,
    show_default=True,
    help="Minimum peptide length.",
)
@click.option(
    "--max-peptide-length",
    type=int,
    default=12,
    show_default=True,
    help="Maximum peptide length.",
)
@click.option(
    "--outlier-distance",
    type=float,
    default=0.2,
    show_default=True,
    help="Distance threshold for outliers.",
)
@click.option(
    "--hla-file",
    default=None,
    required=False,
    help="Path to the fasta file or pre-computed MHC protein embeddings file (.pkl) or fasta file. "
    "If None, a default embeddings file cotaining 15672 alleles is provided. "
    "If your desired alleles are not included in the default file, ",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default="cuda",
    show_default=True,
    help="Device to use. Options: 'cpu', 'cuda' (for NVIDIA GPUs), or 'mps' (for Apple Silicon GPUs).",
)
@click.option(
    "--use-pseudo",
    default=False,
    required=False,
    help="If use pseudo (netMHCpan) sequences for MHC embedding.",
)
def deconvolute_and_predict_peptides(
    peptide_file_to_deconv,
    peptide_file_to_predict,
    n_centroids,
    out_folder,
    out_fasta_format,
    min_peptide_length,
    max_peptide_length,
    outlier_distance,
    hla_file,
    device,
    use_pseudo,
):
    import fennomix_mhc.pipeline_api as pipeline_api

    pipeline_api.deconvolute_and_predict_peptides(
        peptide_file_to_deconv,
        peptide_file_to_predict,
        n_centroids,
        out_folder,
        out_fasta_format,
        min_peptide_length,
        max_peptide_length,
        outlier_distance,
        hla_file,
        device,
        use_pseudo=use_pseudo,
    )


@run.command(
    "train-binding-classifier",
    help="Train a supervised peptide-HLA classifier with fixed embeddings or optional encoder fine-tuning.",
)
@click.option(
    "--dataset-path",
    type=click.Path(exists=True),
    required=True,
    help="Path to a CSV file with peptide/HLA labels, e.g. Munis el_train.csv.",
)
@click.option(
    "--out-folder",
    type=click.Path(),
    required=True,
    help="Output directory for the classifier checkpoint and metrics.",
)
@click.option(
    "--validation-dataset-path",
    type=click.Path(exists=True),
    default=None,
    required=False,
    help="Optional external validation CSV. If provided, the internal split is skipped.",
)
@click.option(
    "--validation-fraction",
    type=float,
    default=0.05,
    show_default=True,
    help="Fraction of samples used for validation.",
)
@click.option(
    "--batch-size",
    type=int,
    default=4096,
    show_default=True,
    help="Training batch size for the classifier head.",
)
@click.option(
    "--embedding-batch-size",
    type=int,
    default=4096,
    show_default=True,
    help="Batch size used when embedding unique peptides.",
)
@click.option(
    "--epochs",
    type=int,
    default=5,
    show_default=True,
    help="Number of training epochs.",
)
@click.option(
    "--head-learning-rate",
    type=float,
    default=1e-3,
    show_default=True,
    help="Learning rate for the classifier head optimizer.",
)
@click.option(
    "--learning-rate",
    type=float,
    default=None,
    required=False,
    hidden=True,
    help="Legacy alias for --head-learning-rate.",
)
@click.option(
    "--weight-decay",
    type=float,
    default=1e-5,
    show_default=True,
    help="Weight decay for the classifier head optimizer.",
)
@click.option(
    "--dropout",
    type=float,
    default=0.2,
    show_default=True,
    help="Dropout used inside the classifier head.",
)
@click.option(
    "--hidden-dims",
    type=str,
    default="512,128",
    show_default=True,
    help="Comma-separated MLP hidden layer sizes.",
)
@click.option(
    "--min-peptide-length",
    type=int,
    default=8,
    show_default=True,
    help="Minimum peptide length kept from the classification dataset.",
)
@click.option(
    "--max-peptide-length",
    type=int,
    default=15,
    show_default=True,
    help="Maximum peptide length kept from the classification dataset.",
)
@click.option(
    "--random-state",
    type=int,
    default=42,
    show_default=True,
    help="Random seed for the train/validation split.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default="cuda",
    show_default=True,
    help="Device to use. Options: 'cpu', 'cuda', or 'mps'.",
)
@click.option(
    "--use-pseudo",
    default=False,
    required=False,
    help="If use pseudo (netMHCpan) sequences for peptide/HLA embeddings.",
)
@click.option(
    "--hla-file",
    default=None,
    required=False,
    help="Optional custom HLA embedding library (.pkl) or HLA fasta file to merge with the builtin library.",
)
@click.option(
    "--use-flanks",
    is_flag=True,
    help="Use left/right flank sequences as additional side features.",
)
@click.option(
    "--left-flank-column",
    type=str,
    default="left",
    show_default=True,
    help="Column name containing the left flank sequence.",
)
@click.option(
    "--right-flank-column",
    type=str,
    default="right",
    show_default=True,
    help="Column name containing the right flank sequence.",
)
@click.option(
    "--separate-flank-encoder",
    is_flag=True,
    help="Use a dedicated encoder for flank sequences instead of sharing the peptide encoder.",
)
@click.option(
    "--fine-tune-peptide-encoder",
    is_flag=True,
    help="Unfreeze the peptide encoder and optimize it jointly with the classifier head.",
)
@click.option(
    "--fine-tune-flank-encoder",
    is_flag=True,
    help="Unfreeze the dedicated flank encoder. Requires --use-flanks and --separate-flank-encoder.",
)
@click.option(
    "--pretrained-peptide-encoder-init/--random-init-peptide-encoder",
    default=True,
    show_default=True,
    help="Initialize the peptide encoder from the pretrained checkpoint or from random weights.",
)
@click.option(
    "--pretrained-flank-encoder-init/--random-init-flank-encoder",
    default=True,
    show_default=True,
    help="Initialize the dedicated flank encoder from the pretrained peptide checkpoint or from random weights.",
)
@click.option(
    "--fine-tune-hla-encoder",
    is_flag=True,
    help="Unfreeze the HLA encoder while keeping upstream ESM embeddings frozen.",
)
@click.option(
    "--peptide-encoder-learning-rate",
    type=float,
    default=1e-5,
    show_default=True,
    help="Learning rate for the peptide encoder when fine-tuning is enabled.",
)
@click.option(
    "--encoder-learning-rate",
    type=float,
    default=None,
    required=False,
    hidden=True,
    help="Legacy alias for --peptide-encoder-learning-rate.",
)
@click.option(
    "--hla-encoder-learning-rate",
    type=float,
    default=5e-6,
    show_default=True,
    help="Learning rate for the HLA encoder when HLA fine-tuning is enabled.",
)
@click.option(
    "--flank-encoder-learning-rate",
    type=float,
    default=1e-5,
    show_default=True,
    help="Learning rate for the flank encoder when flank fine-tuning is enabled.",
)
@click.option(
    "--resume-checkpoint-path",
    type=click.Path(exists=True),
    default=None,
    required=False,
    help="Optional classifier checkpoint to continue training from.",
)
@click.option(
    "--num-workers",
    type=int,
    default=0,
    show_default=True,
    help="Number of dataloader worker processes.",
)
@click.option(
    "--max-rows",
    type=int,
    default=None,
    required=False,
    help="Optional row cap for quick experiments/debug runs.",
)
@click.option(
    "--pos-weight",
    type=float,
    default=None,
    required=False,
    help="Optional positive-class weight for BCEWithLogitsLoss.",
)
@click.option(
    "--scheduler",
    type=click.Choice(["none", "cosine"]),
    default="none",
    show_default=True,
    help="Optional learning-rate scheduler.",
)
@click.option(
    "--scheduler-warmup-fraction",
    type=float,
    default=0.05,
    show_default=True,
    help="Warmup fraction used by the learning-rate scheduler.",
)
@click.option(
    "--early-stopping-patience",
    type=int,
    default=None,
    required=False,
    help="Stop training after this many non-improving epochs. Disabled if omitted.",
)
@click.option(
    "--early-stopping-min-delta",
    type=float,
    default=0.0,
    show_default=True,
    help="Minimum validation AP improvement required to reset early stopping.",
)
def train_binding_classifier(
    dataset_path,
    out_folder,
    validation_dataset_path,
    validation_fraction,
    batch_size,
    embedding_batch_size,
    epochs,
    head_learning_rate,
    learning_rate,
    weight_decay,
    dropout,
    hidden_dims,
    min_peptide_length,
    max_peptide_length,
    random_state,
    device,
    use_pseudo,
    hla_file,
    use_flanks,
    left_flank_column,
    right_flank_column,
    separate_flank_encoder,
    fine_tune_peptide_encoder,
    fine_tune_flank_encoder,
    pretrained_peptide_encoder_init,
    pretrained_flank_encoder_init,
    fine_tune_hla_encoder,
    peptide_encoder_learning_rate,
    encoder_learning_rate,
    hla_encoder_learning_rate,
    flank_encoder_learning_rate,
    resume_checkpoint_path,
    num_workers,
    max_rows,
    pos_weight,
    scheduler,
    scheduler_warmup_fraction,
    early_stopping_patience,
    early_stopping_min_delta,
):
    import fennomix_mhc.pipeline_api as pipeline_api

    if learning_rate is not None:
        head_learning_rate = learning_rate
    if encoder_learning_rate is not None:
        peptide_encoder_learning_rate = encoder_learning_rate

    hidden_dims_tuple = tuple(
        int(dim.strip()) for dim in hidden_dims.split(",") if dim.strip()
    )
    pipeline_api.train_binding_classifier(
        dataset_path=dataset_path,
        out_folder=out_folder,
        validation_dataset_path=validation_dataset_path,
        validation_fraction=validation_fraction,
        batch_size=batch_size,
        embedding_batch_size=embedding_batch_size,
        epochs=epochs,
        head_learning_rate=head_learning_rate,
        weight_decay=weight_decay,
        dropout=dropout,
        hidden_dims=hidden_dims_tuple,
        min_peptide_length=min_peptide_length,
        max_peptide_length=max_peptide_length,
        random_state=random_state,
        device=device,
        use_pseudo=use_pseudo,
        hla_file_path=hla_file,
        use_flanks=use_flanks,
        left_flank_column=left_flank_column,
        right_flank_column=right_flank_column,
        separate_flank_encoder=separate_flank_encoder,
        fine_tune_peptide_encoder=fine_tune_peptide_encoder,
        fine_tune_flank_encoder=fine_tune_flank_encoder,
        init_peptide_encoder_from_pretrained=pretrained_peptide_encoder_init,
        init_flank_encoder_from_pretrained=pretrained_flank_encoder_init,
        peptide_encoder_learning_rate=peptide_encoder_learning_rate,
        flank_encoder_learning_rate=flank_encoder_learning_rate,
        fine_tune_hla_encoder=fine_tune_hla_encoder,
        hla_encoder_learning_rate=hla_encoder_learning_rate,
        resume_checkpoint_path=resume_checkpoint_path,
        num_workers=num_workers,
        max_rows=max_rows,
        pos_weight=pos_weight,
        scheduler=scheduler,
        scheduler_warmup_fraction=scheduler_warmup_fraction,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        learning_rate=learning_rate,
        encoder_learning_rate=encoder_learning_rate,
    )


@run.command(
    "predict-binding-classifier",
    help="Score peptide-HLA pairs with a trained binding classifier checkpoint.",
)
@click.option(
    "--dataset-path",
    type=click.Path(exists=True),
    required=True,
    help="Path to the input CSV containing peptide/HLA pairs.",
)
@click.option(
    "--checkpoint-path",
    type=click.Path(exists=True),
    required=True,
    help="Path to `binding_classifier.pt` produced during training.",
)
@click.option(
    "--out-file",
    type=click.Path(),
    required=True,
    help="Path to the output CSV with classifier scores.",
)
@click.option(
    "--peptide-column",
    type=str,
    default="pep",
    show_default=True,
    help="Column name containing peptide sequences.",
)
@click.option(
    "--allele-column",
    type=str,
    default="mhc",
    show_default=True,
    help="Column name containing HLA allele names.",
)
@click.option(
    "--left-flank-column",
    type=str,
    default=None,
    help="Left flank column override; otherwise use checkpoint setting (normally left).",
)
@click.option(
    "--right-flank-column",
    type=str,
    default=None,
    help="Right flank column override; otherwise use checkpoint setting (normally right).",
)
@click.option(
    "--allow-empty-boundary-flanks",
    is_flag=True,
    default=False,
    help="Allow legacy empty flanks ONLY for confirmed protein boundaries, not unknown context.",
)
@click.option(
    "--hla-file",
    default=None,
    required=False,
    help="Optional custom HLA embedding library (.pkl) or HLA fasta file to merge with the builtin library.",
)
@click.option(
    "--min-peptide-length",
    type=int,
    default=8,
    show_default=True,
    help="Minimum peptide length kept for scoring.",
)
@click.option(
    "--max-peptide-length",
    type=int,
    default=15,
    show_default=True,
    help="Maximum peptide length kept for scoring.",
)
@click.option(
    "--batch-size",
    type=int,
    default=4096,
    show_default=True,
    help="Batch size for classifier scoring.",
)
@click.option(
    "--embedding-batch-size",
    type=int,
    default=4096,
    show_default=True,
    help="Batch size used when embedding unique peptides.",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "cuda", "mps"]),
    default="cuda",
    show_default=True,
    help="Device to use. Options: 'cpu', 'cuda', or 'mps'.",
)
@click.option(
    "--max-rows",
    type=int,
    default=None,
    required=False,
    help="Optional row cap for quick prediction smoke tests.",
)
def predict_binding_classifier(
    dataset_path,
    checkpoint_path,
    out_file,
    peptide_column,
    allele_column,
    left_flank_column,
    right_flank_column,
    hla_file,
    min_peptide_length,
    max_peptide_length,
    batch_size,
    embedding_batch_size,
    device,
    max_rows,
    allow_empty_boundary_flanks,
):
    import fennomix_mhc.pipeline_api as pipeline_api

    try:
        pipeline_api.predict_binding_classifier(
            dataset_path=dataset_path,
            checkpoint_path=checkpoint_path,
            out_file=out_file,
            peptide_column=peptide_column,
            allele_column=allele_column,
            left_flank_column=left_flank_column,
            right_flank_column=right_flank_column,
            hla_file_path=hla_file,
            min_peptide_length=min_peptide_length,
            max_peptide_length=max_peptide_length,
            batch_size=batch_size,
            embedding_batch_size=embedding_batch_size,
            device=device,
            max_rows=max_rows,
            allow_empty_boundary_flanks=allow_empty_boundary_flanks,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    run()
