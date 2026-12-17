"""E2E tests for the predictor domain."""

import numpy as np
import pytest

from openprotein import OpenProtein
from openprotein.common.reduction import ReductionType
from openprotein.data import AssayDataset
from openprotein.errors import HTTPError, InvalidParameterError
from openprotein.predictor import KernelType
from tests.e2e.config import scaled_timeout
from tests.utils.sequences import random_sequence_fake

# Model configurations for predictor training
PREDICTOR_MODELS = [
    ("esm2_t33_650M_UR50D", ReductionType.MEAN),
    ("prot-seq", ReductionType.MEAN),
    ("poet", ReductionType.MEAN),
    ("poet-2", ReductionType.MEAN),
]

TIMEOUT = scaled_timeout(2.0)
SVD_TIMEOUT = scaled_timeout(3.0)

# SVD configurations for predictor training
SVD_CONFIGS = [
    ("esm2_t33_650M_UR50D", 32),
    ("prot-seq", 64),
]


def _assert_prediction_arrays(
    mus: np.ndarray, vs: np.ndarray, rows: int, cols: int
) -> None:
    assert isinstance(mus, np.ndarray)
    assert isinstance(vs, np.ndarray)
    assert mus.shape == (rows, cols)
    assert vs.shape == (rows, cols)
    assert np.isfinite(mus).all()
    assert np.isfinite(vs).all()
    assert np.all(vs >= 0.0)


@pytest.mark.e2e
@pytest.mark.parametrize("model_id,reduction", PREDICTOR_MODELS)
def test_predictor_training_single_model(
    session: OpenProtein,
    assay_small: AssayDataset,
    model_id: str,
    reduction: ReductionType,
):
    """
    A GP predictor trains on each embedding model and predicts.
    """
    # Get the embedding model
    embedding_model = session.embedding.get_model(model_id)

    # Get the first measurement name from the assay
    property_name = assay_small.measurement_names[0]

    # Train the predictor
    predictor_future = embedding_model.fit_gp(
        assay=assay_small, properties=[property_name], reduction=reduction
    )

    # Wait for training to complete
    assert predictor_future.wait(timeout=TIMEOUT), (
        f"Predictor training failed for {model_id}"
    )
    predictor_model = predictor_future

    # Validate predictor metadata
    assert predictor_model.id is not None
    assert predictor_model.training_assay.id == assay_small.id

    # Make a prediction
    test_sequence = b"MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLV"
    prediction_future = predictor_model.predict(sequences=[test_sequence])
    mus, vs = prediction_future.wait(timeout=TIMEOUT)

    # Validate prediction output
    _assert_prediction_arrays(mus=mus, vs=vs, rows=1, cols=1)


@pytest.mark.e2e
def test_predictor_parallel_training(session: OpenProtein, assay_small: AssayDataset):
    """
    Concurrent training jobs all complete and predict.
    """
    property_name = assay_small.measurement_names[0]

    # Submit training jobs for multiple models in parallel
    futures = []
    for model_id, reduction in PREDICTOR_MODELS:
        embedding_model = session.embedding.get_model(model_id)
        predictor_future = embedding_model.fit_gp(
            assay=assay_small, properties=[property_name], reduction=reduction
        )
        futures.append((model_id, predictor_future))

    # Wait for all training jobs to complete
    for model_id, future in futures:
        assert future.wait(timeout=TIMEOUT), f"Training failed for {model_id}"

    # Validate all predictors can make predictions
    test_sequence = b"MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLV"
    for model_id, predictor in futures:
        prediction_future = predictor.predict(sequences=[test_sequence])
        mus, vs = prediction_future.wait(timeout=TIMEOUT)
        _assert_prediction_arrays(mus=mus, vs=vs, rows=1, cols=1)


@pytest.mark.e2e
@pytest.mark.parametrize("num_properties", [1, 2, 3])
@pytest.mark.skip("Multitask models are not supported for now")
def test_predictor_multitask(
    session: OpenProtein, assay_small: AssayDataset, num_properties: int
):
    # Get the first N measurement names
    properties = assay_small.measurement_names[:num_properties]

    # Train multitask predictor
    embedding_model = session.embedding.esm2
    predictor_future = embedding_model.fit_gp(
        assay=assay_small, properties=properties, reduction=ReductionType.MEAN
    )

    assert predictor_future.wait(timeout=TIMEOUT), "Multitask training failed"
    predictor_model = predictor_future

    # Make predictions
    test_sequence = b"MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLV"
    prediction_future = predictor_model.predict(sequences=[test_sequence])
    mus, vs = prediction_future.wait(timeout=TIMEOUT)

    # Validate output shape matches number of properties
    _assert_prediction_arrays(mus=mus, vs=vs, rows=1, cols=num_properties)


@pytest.mark.e2e
@pytest.mark.parametrize("num_sequences", [1, 10, 50])
def test_predictor_batch_prediction(
    session: OpenProtein, assay_small: AssayDataset, num_sequences: int
):
    # Train a predictor
    embedding_model = session.embedding.esm2
    property_name = assay_small.measurement_names[0]

    predictor_future = embedding_model.fit_gp(
        assay=assay_small, properties=[property_name], reduction=ReductionType.MEAN
    )
    assert predictor_future.wait(timeout=TIMEOUT)
    predictor_model = predictor_future

    # Generate test sequences
    seq_len = assay_small.sequence_length or 346
    test_sequences = [random_sequence_fake(seq_len) for _ in range(num_sequences)]

    # Make batch predictions
    prediction_future = predictor_model.predict(sequences=test_sequences)
    mus, vs = prediction_future.wait(timeout=TIMEOUT)

    # Validate batch output
    _assert_prediction_arrays(mus=mus, vs=vs, rows=num_sequences, cols=1)


@pytest.mark.e2e
@pytest.mark.parametrize(
    "assay_fixture",
    ["assay_small", "assay_medium", "assay_large"],
)
def test_predictor_different_dataset_sizes(
    session: OpenProtein, assay_fixture: str, request
):
    """
    Predictors train on small, medium and large assay datasets.
    """
    # Get the fixture dynamically
    try:
        assay = request.getfixturevalue(assay_fixture)
    except pytest.FixtureLookupError:
        pytest.skip(f"Fixture {assay_fixture} not available")

    # Train predictor
    embedding_model = session.embedding.esm2
    property_name = assay.measurement_names[0]

    predictor_future = embedding_model.fit_gp(
        assay=assay, properties=[property_name], reduction=ReductionType.MEAN
    )

    # Larger datasets may take longer
    timeout = TIMEOUT * (2 if "large" in assay_fixture else 1)
    assert predictor_future.wait(timeout=timeout), (
        f"Training failed for {assay_fixture}"
    )

    # Validate prediction works
    test_sequence = b"MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLV"
    prediction_future = predictor_future.predict(sequences=[test_sequence])
    mus, vs = prediction_future.wait(timeout=TIMEOUT)
    _assert_prediction_arrays(mus=mus, vs=vs, rows=1, cols=1)


@pytest.mark.e2e
def test_predictor_retrieval_by_id(session: OpenProtein, assay_small: AssayDataset):
    # Train a predictor
    embedding_model = session.embedding.esm2
    property_name = assay_small.measurement_names[0]

    predictor_future = embedding_model.fit_gp(
        assay=assay_small, properties=[property_name], reduction=ReductionType.MEAN
    )
    assert predictor_future.wait(timeout=TIMEOUT)
    original_predictor = predictor_future

    # Retrieve by ID
    retrieved_predictor = session.predictor.get_predictor(original_predictor.id)

    assert retrieved_predictor.id == original_predictor.id
    assert retrieved_predictor.training_assay.id == assay_small.id

    # Validate prediction works with retrieved predictor
    test_sequence = b"MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLV"
    prediction_future = retrieved_predictor.predict(sequences=[test_sequence])
    mus, vs = prediction_future.wait(timeout=TIMEOUT)
    _assert_prediction_arrays(mus=mus, vs=vs, rows=1, cols=1)


@pytest.mark.e2e
def test_predictor_error_handling_invalid_sequence(
    session: OpenProtein, assay_small: AssayDataset
):
    # Train a predictor
    embedding_model = session.embedding.esm2
    property_name = assay_small.measurement_names[0]

    predictor_future = embedding_model.fit_gp(
        assay=assay_small, properties=[property_name], reduction=ReductionType.MEAN
    )
    assert predictor_future.wait(timeout=TIMEOUT)
    predictor_model = predictor_future

    # Try to predict with invalid sequence
    seq_len = predictor_model.sequence_length or assay_small.sequence_length or 64
    invalid_tokens = b"0123456789!*"
    invalid_sequence = (invalid_tokens * ((seq_len // len(invalid_tokens)) + 1))[
        :seq_len
    ]

    with pytest.raises(
        HTTPError,
        match="Status code 400",  # TODO: surface the HTTP error
    ):  # Adjust exception type based on actual API behavior
        prediction_future = predictor_model.predict(sequences=[invalid_sequence])
        prediction_future.wait(timeout=TIMEOUT)


@pytest.mark.e2e
def test_predictor_error_handling_empty_sequence(
    session: OpenProtein, assay_small: AssayDataset
):
    # Train a predictor
    embedding_model = session.embedding.esm2
    property_name = assay_small.measurement_names[0]

    predictor_future = embedding_model.fit_gp(
        assay=assay_small, properties=[property_name], reduction=ReductionType.MEAN
    )
    assert predictor_future.wait(timeout=TIMEOUT)
    predictor_model = predictor_future

    expected_len = predictor_model.sequence_length
    if expected_len is None:
        with pytest.raises(HTTPError, match="Status code"):
            prediction_future = predictor_model.predict(sequences=[b""])
            prediction_future.wait(timeout=TIMEOUT)
        return

    with pytest.raises(
        InvalidParameterError,
        match=f"Expected sequences to predict to be of length {expected_len}",
    ):
        prediction_future = predictor_model.predict(sequences=[b""])
        prediction_future.wait(timeout=TIMEOUT)


@pytest.mark.e2e
def test_predictor_list_and_pagination(session: OpenProtein):
    page_0 = session.predictor.list_predictors(limit=2, offset=0)
    page_1 = session.predictor.list_predictors(limit=2, offset=2)

    assert len(page_0) <= 2
    assert len(page_1) <= 2
    assert all(model.id for model in page_0)
    assert all(model.id for model in page_1)


@pytest.mark.e2e
@pytest.mark.parametrize("model_id,n_components", SVD_CONFIGS)
def test_predictor_train_on_svd_embeddings(
    session: OpenProtein,
    assay_small: AssayDataset,
    model_id: str,
    n_components: int,
):
    """
    Full workflow: fit SVD, then train a GP predictor on the SVD embeddings.
    """
    # Get the embedding model
    embedding_model = session.embedding.get_model(model_id)

    # Fit SVD model on the assay
    svd_future = embedding_model.fit_svd(assay=assay_small, n_components=n_components)
    svd_model = svd_future.wait(timeout=SVD_TIMEOUT)
    assert svd_model is not None, f"SVD fitting failed for {model_id}"

    # Train predictor on SVD embeddings
    property_name = assay_small.measurement_names[0]
    predictor_future = svd_model.fit_gp(assay=assay_small, properties=[property_name])

    # Wait for training to complete
    assert predictor_future.wait(timeout=TIMEOUT), (
        f"Predictor training on SVD embeddings failed for {model_id}"
    )
    predictor_model = predictor_future

    # Validate predictor metadata
    assert predictor_model.id is not None
    assert predictor_model.training_assay.id == assay_small.id

    # Make a prediction
    seq_len = assay_small.sequence_length or 346
    test_sequence = random_sequence_fake(seq_len)
    prediction_future = predictor_model.predict(sequences=[test_sequence])
    mus, vs = prediction_future.wait(timeout=TIMEOUT)

    # Validate prediction output
    assert isinstance(mus, np.ndarray)
    assert isinstance(vs, np.ndarray)
    assert mus.shape == (1, 1)  # 1 sequence, 1 property
    assert vs.shape == (1, 1)


@pytest.mark.e2e
def test_predictor_parallel_svd_training(
    session: OpenProtein, assay_small: AssayDataset
):
    property_name = assay_small.measurement_names[0]

    # First, fit SVD models in parallel
    svd_futures = []
    for model_id, n_components in SVD_CONFIGS:
        embedding_model = session.embedding.get_model(model_id)
        svd_future = embedding_model.fit_svd(
            assay=assay_small, n_components=n_components
        )
        svd_futures.append((model_id, n_components, svd_future))

    # Wait for all SVD models to be ready
    svd_models = []
    for model_id, n_components, future in svd_futures:
        svd_model = future.wait(timeout=SVD_TIMEOUT)
        assert svd_model is not None, f"SVD fitting failed for {model_id}"
        svd_models.append((model_id, n_components, svd_model))

    # Now train predictors on all SVD models in parallel
    predictor_futures = []
    for model_id, n_components, svd_model in svd_models:
        predictor_future = svd_model.fit_gp(
            assay=assay_small, properties=[property_name]
        )
        predictor_futures.append((model_id, predictor_future))

    # Wait for all training jobs to complete
    for model_id, future in predictor_futures:
        assert future.wait(timeout=TIMEOUT), (
            f"Training on SVD embeddings failed for {model_id}"
        )

    # Validate all predictors can make predictions
    seq_len = assay_small.sequence_length or 346
    test_sequence = random_sequence_fake(seq_len)
    for model_id, predictor in predictor_futures:
        prediction_future = predictor.predict(sequences=[test_sequence])
        mus, vs = prediction_future.wait(timeout=TIMEOUT)
        assert mus.shape == (
            1,
            1,
        ), f"Model {model_id}: unexpected prediction shape"


@pytest.mark.e2e
@pytest.mark.parametrize("n_components", [8, 32, 128])
def test_predictor_svd_different_n_components(
    session: OpenProtein, assay_small: AssayDataset, n_components: int
):
    """
    Predictors train on SVD embeddings across a range of n_components.
    """
    embedding_model = session.embedding.esm2
    property_name = assay_small.measurement_names[0]

    # Fit SVD model
    svd_future = embedding_model.fit_svd(assay=assay_small, n_components=n_components)
    svd_model = svd_future.wait(timeout=SVD_TIMEOUT)
    assert svd_model is not None

    # Train predictor on SVD embeddings
    predictor_future = svd_model.fit_gp(assay=assay_small, properties=[property_name])
    assert predictor_future.wait(timeout=TIMEOUT)
    predictor_model = predictor_future

    # Make predictions
    seq_len = assay_small.sequence_length or 346
    test_sequence = random_sequence_fake(seq_len)
    prediction_future = predictor_model.predict(sequences=[test_sequence])
    mus, vs = prediction_future.wait(timeout=TIMEOUT)

    assert mus.shape == (1, 1)
    assert vs.shape == (1, 1)


@pytest.mark.e2e
def test_predictor_svd_batch_prediction(
    session: OpenProtein, assay_small: AssayDataset
):
    embedding_model = session.embedding.esm2
    property_name = assay_small.measurement_names[0]

    # Fit SVD and train predictor
    svd_future = embedding_model.fit_svd(assay=assay_small, n_components=32)
    svd_model = svd_future.wait(timeout=SVD_TIMEOUT)
    predictor_future = svd_model.fit_gp(assay=assay_small, properties=[property_name])
    assert predictor_future.wait(timeout=TIMEOUT)
    predictor_model = predictor_future

    # Make batch predictions
    num_sequences = 10
    seq_len = assay_small.sequence_length or 346
    test_sequences = [random_sequence_fake(seq_len) for _ in range(num_sequences)]

    prediction_future = predictor_model.predict(sequences=test_sequences)
    mus, vs = prediction_future.wait(timeout=TIMEOUT)

    # Validate batch output
    assert mus.shape == (10, 1)
    assert vs.shape == (10, 1)


# (kernel, extra hyperparameters) for the GP kernels exposed in the client.
# period/alpha are only valid for periodic/rational_quadratic respectively.
KERNEL_CONFIGS = [
    ("linear", {}),
    ("rbf", {}),
    ("matern12", {}),
    ("matern32", {}),
    ("matern52", {}),
    ("periodic", {"period": 1.0}),
    ("rational_quadratic", {"alpha": 1.0}),
]


@pytest.mark.e2e
@pytest.mark.parametrize("kernel,kernel_kwargs", KERNEL_CONFIGS)
def test_predictor_training_kernels(
    session: OpenProtein,
    assay_small: AssayDataset,
    kernel: str,
    kernel_kwargs: dict,
):
    """
    Train a GP predictor with each exposed kernel and confirm the backend
    accepts the kernel (and its hyperparameters), returns valid predictions and
    reports the hyperparameters that kernel has.
    """
    embedding_model = session.embedding.esm2
    property_name = assay_small.measurement_names[0]

    predictor_future = embedding_model.fit_gp(
        assay=assay_small,
        properties=[property_name],
        reduction=ReductionType.MEAN,
        kernel=kernel,
        **kernel_kwargs,
    )

    assert predictor_future.wait(timeout=TIMEOUT), (
        f"Predictor training failed for kernel {kernel!r}"
    )
    predictor_model = predictor_future

    assert predictor_model.id is not None
    assert predictor_model.training_assay.id == assay_small.id

    seq_len = assay_small.sequence_length or 346
    test_sequence = random_sequence_fake(seq_len)
    prediction_future = predictor_model.predict(sequences=[test_sequence])
    mus, vs = prediction_future.wait(timeout=TIMEOUT)

    _assert_prediction_arrays(mus=mus, vs=vs, rows=1, cols=1)

    trained = predictor_model.kernel
    assert trained.type == kernel
    assert predictor_model.mean is not None
    assert predictor_model.noise > 0
    assert trained.outputscale > 0
    if kernel == "linear":
        assert not hasattr(trained, "lengthscale")
    else:
        assert trained.lengthscale > 0
    assert hasattr(trained, "period") == (kernel == "periodic")
    assert hasattr(trained, "alpha") == (kernel == "rational_quadratic")


@pytest.mark.e2e
def test_predictor_training_kernel_enum(
    session: OpenProtein, assay_small: AssayDataset
):
    """
    The KernelType enum is accepted interchangeably with its string value.
    """
    embedding_model = session.embedding.esm2
    property_name = assay_small.measurement_names[0]

    predictor_future = embedding_model.fit_gp(
        assay=assay_small,
        properties=[property_name],
        reduction=ReductionType.MEAN,
        kernel=KernelType.MATERN52,
    )

    assert predictor_future.wait(timeout=TIMEOUT), (
        "Predictor training failed for KernelType.MATERN52"
    )

    seq_len = assay_small.sequence_length or 346
    test_sequence = random_sequence_fake(seq_len)
    mus, vs = predictor_future.predict(sequences=[test_sequence]).wait(timeout=TIMEOUT)
    _assert_prediction_arrays(mus=mus, vs=vs, rows=1, cols=1)


# one linear and one GP kernel; every kernel's training is covered by
# test_predictor_training_kernels.
CROSSVALIDATE_KERNEL_CONFIGS = [
    ("linear", {}),
    ("rbf", {}),
]


@pytest.mark.e2e
@pytest.mark.parametrize("kernel,kernel_kwargs", CROSSVALIDATE_KERNEL_CONFIGS)
def test_predictor_crossvalidate_kernels(
    session: OpenProtein,
    assay_small: AssayDataset,
    kernel: str,
    kernel_kwargs: dict,
):
    """
    Crossvalidate a GP predictor trained with each kernel family and confirm
    the service returns a finite mean and non-negative variance for every
    held-out row of the training assay.
    """
    embedding_model = session.embedding.esm2
    property_name = assay_small.measurement_names[0]

    predictor_future = embedding_model.fit_gp(
        assay=assay_small,
        properties=[property_name],
        reduction=ReductionType.MEAN,
        kernel=kernel,
        **kernel_kwargs,
    )
    assert predictor_future.wait(timeout=TIMEOUT), (
        f"Predictor training failed for kernel {kernel!r}"
    )
    predictor_model = predictor_future

    cv_future = predictor_model.crossvalidate()
    y, mus, variances = cv_future.wait(timeout=TIMEOUT)

    assert len(y) > 0, f"Crossvalidate for kernel {kernel!r} returned no rows"
    assert len(mus) == len(y)
    assert len(variances) == len(y)
    assert np.isfinite(mus.astype(float)).all()
    assert np.isfinite(variances.astype(float)).all()
    assert np.all(variances.astype(float) >= 0.0)


@pytest.mark.e2e
@pytest.mark.parametrize(
    "kernel_kwargs,match",
    [
        ({"kernel": "bogus"}, "Unknown kernel"),
        ({"kernel": "rbf", "period": 2.0}, "`period` is only valid"),
        ({"kernel": "periodic", "period": 0.0}, "`period` must be > 0"),
        ({"kernel": "rbf", "alpha": 2.0}, "`alpha` is only valid"),
        ({"kernel": "rational_quadratic", "alpha": -1.0}, "`alpha` must be > 0"),
    ],
)
def test_predictor_kernel_validation_fails_fast(
    session: OpenProtein,
    assay_small: AssayDataset,
    kernel_kwargs: dict,
    match: str,
):
    """
    Invalid kernel/hyperparameter combinations are rejected client-side before
    any training job is submitted.
    """
    embedding_model = session.embedding.esm2
    property_name = assay_small.measurement_names[0]

    with pytest.raises(InvalidParameterError, match=match):
        embedding_model.fit_gp(
            assay=assay_small,
            properties=[property_name],
            reduction=ReductionType.MEAN,
            **kernel_kwargs,
        )
